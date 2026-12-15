"""Visual buffering benchmark: compute saved vs visual information kept.

    make visual-eval        # = the three steps below (step 2 needs one GPU through Slurm)

    python -m bench.visual_eval gate       # gate + selection on the synthetic episodes, no model (CPU)
    python -m bench.visual_eval requests   # the VLM questions for every strategy -> results/raw/visual_eval/requests.jsonl
    sbatch/srun .venv-vllm/bin/python scripts/vlm_answer.py ...   # answers from the VLM (GPU)
    python -m bench.visual_eval score      # accuracy vs image tokens -> results/visual_eval.json, docs/img/visual_tradeoff.png

Episodes come from bench/visual_set.py (synthetic webcam video with cards held up and
distractors, exact per-frame truth). Frames are fed at the client's rate (2 fps by
default) through the same FrameGate / KeyframeBuffer / select_frames the server uses.
At the end of each episode the strategies choose the images for the turn:

  latest       the latest frame only
  uniform_M    M frames evenly spaced over the episode (the last one is the latest)
  gate_M       the latest frame + up to M-1 keyframes, chosen for diversity (ours)
  all          every frame in the episode (60 at 2 fps): the "send everything" baseline

Without a model ("gate"): keyframes kept vs frames received, card recall (each card has a
keyframe in which it is fully visible), redundant keyframes (same content as the previous
keyframe: motion or lighting, not a new scene), and question coverage (the selection
contains every card the question needs). With a model ("score"): answer accuracy by
keyword match, image tokens per turn, and time to first token.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.ingest.frames import (
    VLM_MAX_SIDE,
    Frame,
    FrameGate,
    GateParams,
    KeyframeBuffer,
    SelectParams,
    all_frames,
    make_thumb,
    qwen_vl_image_tokens,
    resize_jpeg,
    select_frames,
    uniform_frames,
)
from server.metrics.timing import run_info

DATA = ROOT / "data/visual_eval"
TUNE = ROOT / "data/visual_tune"
RAW = ROOT / "results/raw/visual_eval"
BUDGETS = [2, 3, 4, 6]
SYSTEM = (
    "You are a voice assistant looking through the user's webcam during a live call. "
    "You get frames from the last seconds, oldest first, each labelled with how long ago it was captured. "
    "Answer the question in one short sentence."
)


# ---------------------------------------------------------------- episodes
def load_episode(d: Path, fps: float) -> tuple[dict, list[Frame], list[dict]]:
    ep = json.loads((d / "episode.json").read_text())
    step = ep["fps"] / fps
    if abs(step - round(step)) > 1e-6:
        raise SystemExit(f"cannot subsample {ep['fps']} fps episodes to {fps} fps")
    step = round(step)
    files = sorted((d / "frames").glob("*.jpg"))
    frames, truth = [], []
    for f, fr in list(zip(files, ep["frames"], strict=True))[::step]:
        jpeg = f.read_bytes()
        frames.append(Frame(id=fr["i"], t_ms=float(fr["t_ms"]), thumb=make_thumb(jpeg), jpeg=jpeg))
        truth.append(fr)
    return ep, frames, truth


def run_gate(frames: list[Frame], gp: GateParams, buffer_size: int = 8) -> tuple[KeyframeBuffer, list[Frame]]:
    gate, buf, kept = FrameGate(gp), KeyframeBuffer(buffer_size), []
    for f in frames:
        f.reason, f.score, f.region, f.repeats = "", 0.0, None, 0  # frames are reused across sweep runs
        buf.latest = f
        if gate.feed(f) is not None:
            buf.add_keyframe(f)
            kept.append(f)
    return buf, kept


def strategies(
    frames: list[Frame], buf: KeyframeBuffer, sp: SelectParams, window_s: float
) -> dict[str, list[Frame]]:
    now = frames[-1].t_ms
    out = {"latest": [frames[-1]]}
    for m in BUDGETS:
        out[f"uniform_{m}"] = uniform_frames(frames, now, m, window_s)
        out[f"gate_{m}"] = select_frames(buf, now, replace(sp, budget=m))
    out["all"] = all_frames(frames, now, window_s)
    return out


def needed_cards(q: dict, ep: dict) -> set[int]:
    return {c["id"] for c in ep["cards"]} if q["kind"] == "count" else {q["card"]}


def gate_metrics(ep: dict, frames: list[Frame], truth: list[dict], kept: list[Frame]) -> dict:
    content = {f.id: t["card"] for f, t in zip(frames, truth, strict=True)}
    kept_cards = {content[k.id] for k in kept if content[k.id] is not None}
    redundant, prev = 0, object()
    for k in kept:
        c = content[k.id]
        if k.reason in ("change", "unsettled") and c == prev:
            redundant += 1
        prev = c
    reasons: dict[str, int] = {}
    for k in kept:
        reasons[k.reason] = reasons.get(k.reason, 0) + 1
    return {
        "frames": len(frames),
        "keyframes": len(kept),
        "cards": len(ep["cards"]),
        "cards_with_keyframe": len(kept_cards),
        "redundant_keyframes": redundant,
        "reasons": reasons,
    }


def image_tokens(frames: list[Frame]) -> int:
    tot = 0
    for f in frames:
        s = min(1.0, VLM_MAX_SIDE / max(f.thumb.width, f.thumb.height))
        tot += qwen_vl_image_tokens(round(f.thumb.width * s), round(f.thumb.height * s))
    return tot


# ---------------------------------------------------------------- gate step
def cmd_gate(a: argparse.Namespace) -> dict:
    from bench.visual_set import generate

    for d, n, seed in ((DATA, a.episodes, 1000), (TUNE, a.tune_episodes, 5000)):
        if not (d / f"ep{n - 1:03d}" / "episode.json").exists():
            print(f"[visual] generating {n} episodes in {d.relative_to(ROOT)} ...", file=sys.stderr)
            generate(n, d, seed)

    base = GateParams()
    # 1. sweep the gate on the tuning episodes (different seeds from the test set)
    tune = [load_episode(d, a.fps) for d in sorted(TUNE.glob("ep*"))[: a.tune_episodes]]
    sweep = []
    sp0 = SelectParams()
    for thr in (0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
        for st in (0.01, 0.02, 0.03):
            gp = replace(base, change_thr=thr, stable_thr=st)
            tot = {
                "frames": 0,
                "keyframes": 0,
                "cards": 0,
                "cards_with_keyframe": 0,
                "redundant_keyframes": 0,
            }
            cov = {m: [] for m in (3, 4)}
            for ep, frames, truth in tune:
                buf, kept = run_gate(frames, gp)
                m = gate_metrics(ep, frames, truth, kept)
                for k in tot:
                    tot[k] += m[k]
                content = {f.id: t["card"] for f, t in zip(frames, truth, strict=True)}
                for b in cov:
                    shown = {
                        content[f.id] for f in select_frames(buf, frames[-1].t_ms, replace(sp0, budget=b))
                    } - {None}
                    cov[b] += [needed_cards(q, ep) <= shown for q in ep["questions"]]
            sweep.append(
                {
                    "change_thr": thr,
                    "stable_thr": st,
                    "card_recall": round(tot["cards_with_keyframe"] / tot["cards"], 4),
                    "kept_pct": round(100 * tot["keyframes"] / tot["frames"], 2),
                    "redundant_per_episode": round(tot["redundant_keyframes"] / len(tune), 2),
                    "coverage_gate_3": round(float(np.mean(cov[3])), 4),
                    "coverage_gate_4": round(float(np.mean(cov[4])), 4),
                }
            )
    print(f"{'change':>7}{'stable':>7}{'recall':>8}{'kept%':>7}{'redund':>8}{'cov@3':>7}{'cov@4':>7}")
    for r in sweep:
        print(
            f"{r['change_thr']:>7}{r['stable_thr']:>7}{r['card_recall']:>8.3f}{r['kept_pct']:>7.1f}{r['redundant_per_episode']:>8.2f}{r['coverage_gate_3']:>7.2f}{r['coverage_gate_4']:>7.2f}"
        )

    # 2. the test episodes with the configured gate
    gp = replace(base, change_thr=a.change_thr, stable_thr=a.stable_thr)
    sp = SelectParams()
    per_ep, cover, tokens, n_images = [], {}, {}, {}
    t_thumb = []
    for d in sorted(DATA.glob("ep*"))[: a.episodes]:
        t0 = time.perf_counter()
        ep, frames, truth = load_episode(d, a.fps)
        t_thumb.append((time.perf_counter() - t0) / len(frames) * 1000)
        buf, kept = run_gate(frames, gp)
        per_ep.append({"episode": ep["id"], **gate_metrics(ep, frames, truth, kept)})
        content = {f.id: t["card"] for f, t in zip(frames, truth, strict=True)}
        window = ep["duration_s"] + 1
        for name, sel in strategies(frames, buf, sp, window).items():
            shown = {content[f.id] for f in sel} - {None}
            tokens.setdefault(name, []).append(image_tokens(sel))
            n_images.setdefault(name, []).append(len(sel))
            for q in ep["questions"]:
                ok = needed_cards(q, ep) <= shown
                cover.setdefault(name, {}).setdefault(q["kind"], []).append(ok)
                cover[name].setdefault("all", []).append(ok)
    tot = {
        k: sum(e[k] for e in per_ep)
        for k in ("frames", "keyframes", "cards", "cards_with_keyframe", "redundant_keyframes")
    }
    summary = {
        "frames_in": tot["frames"],
        "keyframes": tot["keyframes"],
        "kept_pct": round(100 * tot["keyframes"] / tot["frames"], 2),
        "card_recall": round(tot["cards_with_keyframe"] / tot["cards"], 4),
        "redundant_per_episode": round(tot["redundant_keyframes"] / len(per_ep), 2),
        "thumb_ms_per_frame": round(float(np.median(t_thumb)), 2),
    }
    coverage = {
        name: {
            "images_per_turn": round(float(np.mean(n_images[name])), 2),
            "image_tokens_per_turn": round(float(np.mean(tokens[name]))),
            **{k: round(float(np.mean(v)), 4) for k, v in cv.items()},
        }
        for name, cv in cover.items()
    }
    out = {
        "run": run_info(
            fps=a.fps, gate=asdict(gp), select=asdict(sp), when=time.strftime("%Y-%m-%dT%H:%M:%S%z")
        ),
        "episodes": len(per_ep),
        "gate": summary,
        "gate_sweep_tuning_set": sweep,
        "coverage": coverage,
        "per_episode": per_ep,
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "gate.json").write_text(json.dumps(out, indent=1) + "\n")
    summary_out = {k: v for k, v in out.items() if k != "per_episode"}
    (ROOT / "results/visual_gate.json").write_text(json.dumps(summary_out, indent=1) + "\n")
    print(f"gate: {json.dumps(summary)}")
    print(
        f"\n{'strategy':<11}{'images':>7}{'tokens':>8}{'current':>9}{'previous':>9}{'first':>7}{'count':>7}{'all':>7}"
    )
    for name, c in coverage.items():
        print(
            f"{name:<11}{c['images_per_turn']:>7}{c['image_tokens_per_turn']:>8}{c['current']:>9.2f}{c.get('previous', 0):>9.2f}{c['first']:>7.2f}{c['count']:>7.2f}{c['all']:>7.2f}"
        )
    return out


# ---------------------------------------------------------------- requests step
def cmd_requests(a: argparse.Namespace) -> None:
    gp = GateParams(change_thr=a.change_thr, stable_thr=a.stable_thr)
    sp = SelectParams()
    img_dir = RAW / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with (RAW / "requests.jsonl").open("w") as out:
        for d in sorted(DATA.glob("ep*"))[: a.episodes]:
            ep, frames, _ = load_episode(d, a.fps)
            buf, _ = run_gate(frames, gp)
            now = frames[-1].t_ms
            for name, sel in strategies(frames, buf, sp, ep["duration_s"] + 1).items():
                images = []
                for f in sel:
                    p = img_dir / ep["id"] / f"{f.id:06d}.jpg"
                    if not p.exists():
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(resize_jpeg(f.jpeg)[0])  # the same resize the server does for keyframes
                    images.append(
                        {"path": str(p.relative_to(ROOT)), "age_s": round((now - f.t_ms) / 1000, 1)}
                    )
                for q in ep["questions"]:
                    rec = {
                        "id": f"{ep['id']}/{name}/{q['kind']}",
                        "episode": ep["id"],
                        "strategy": name,
                        "qkind": q["kind"],
                        "question": q["question"],
                        "keywords": q["keywords"],
                        "images": images,
                        "est_image_tokens": image_tokens(sel),
                    }
                    out.write(json.dumps(rec) + "\n")
                    n += 1
    print(f"wrote {n} requests to {(RAW / 'requests.jsonl').relative_to(ROOT)}")


# ---------------------------------------------------------------- score step
def keyword_match(answer: str, groups: list[list[str]]) -> bool:
    import re

    words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    return all(any(k in words for k in g) for g in groups)


def cmd_score(a: argparse.Namespace) -> None:
    reqs = {
        json.loads(line)["id"]: json.loads(line) for line in (RAW / "requests.jsonl").read_text().splitlines()
    }
    src = RAW / a.tag if a.tag else RAW  # vlm_answer.py --out results/raw/visual_eval/<tag> for other models
    ans = [json.loads(line) for line in (src / "answers.jsonl").read_text().splitlines()]
    timing = json.loads((src / "timing.json").read_text()) if (src / "timing.json").exists() else {}
    suffix = f"_{a.tag}" if a.tag else ""
    gate = json.loads((RAW / "gate.json").read_text())
    by: dict[str, dict] = {}
    for r in ans:
        q = reqs[r["id"]]
        ok = keyword_match(r["answer"], q["keywords"])
        s = by.setdefault(q["strategy"], {"ok": {}, "prompt_tokens": [], "images": []})
        s["ok"].setdefault(q["qkind"], []).append(ok)
        s["ok"].setdefault("all", []).append(ok)
        s["prompt_tokens"].append(r["prompt_tokens"])
        s["images"].append(len(q["images"]))
    text_only = timing.get("text_only_prompt_tokens")
    order = ["latest"] + [f"{f}_{m}" for f in ("uniform", "gate") for m in BUDGETS] + ["all"]
    results = {}
    for name in order:
        if name not in by:
            continue
        s = by[name]
        pt = float(np.mean(s["prompt_tokens"]))
        results[name] = {
            "images_per_turn": round(float(np.mean(s["images"])), 2),
            "prompt_tokens": round(pt),
            "image_tokens": round(pt - text_only) if text_only else None,
            "accuracy": {k: round(float(np.mean(v)), 4) for k, v in s["ok"].items()},
            "n": len(s["ok"]["all"]),
            "ttft_ms_p50": timing.get("ttft_ms", {}).get(name, {}).get("p50"),
            "coverage": gate["coverage"].get(name, {}).get("all"),
        }
    out = {
        "run": run_info(model=timing.get("model"), when=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
        "gate": gate["gate"],
        "gate_params": gate["run"]["gate"],
        "fps": gate["run"]["fps"],
        "episodes": gate["episodes"],
        "strategies": results,
        "gate_sweep_tuning_set": gate["gate_sweep_tuning_set"],
        "timing": timing,
    }
    (ROOT / f"results/visual_eval{suffix}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"{'strategy':<11}{'images':>7}{'img tok':>8}{'TTFT':>7}{'cover':>7}{'acc':>6}{'current':>8}{'previous':>9}{'first':>6}{'count':>6}"
    )
    for name, r in results.items():
        acc = r["accuracy"]
        print(
            f"{name:<11}{r['images_per_turn']:>7}{r['image_tokens']!s:>8}{r['ttft_ms_p50']!s:>7}{r['coverage']!s:>7}"
            f"{acc['all']:>6.2f}{acc['current']:>8.2f}{acc.get('previous', 0):>9.2f}{acc['first']:>6.2f}{acc['count']:>6.2f}"
        )
    plot(results, ROOT / f"docs/img/visual_tradeoff{suffix}.png", timing.get("model", "VLM"))


def plot(results: dict, path: Path, model: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    fams = {"uniform": ("#8a8f98", "o", "Uniform sampling"), "gate": ("#2563eb", "o", "Keyframe gate (ours)")}
    for fam, (color, marker, label) in fams.items():
        pts = [
            (r["image_tokens"], r["accuracy"]["all"], n.split("_")[1])
            for n, r in results.items()
            if n.startswith(fam)
        ]
        if not pts:
            continue
        xs, ys, ms = zip(*sorted(pts), strict=True)
        ax.plot(xs, ys, marker=marker, color=color, label=label, linewidth=2)
        for x, y, m in zip(xs, ys, ms, strict=True):
            ax.annotate(f"{m}", (x, y), textcoords="offset points", xytext=(4, -11), fontsize=8, color=color)
    for name, color, label in (
        ("latest", "#d97706", "Latest frame only"),
        ("all", "#1c1917", "All frames (2 fps)"),
    ):
        if name in results:
            r = results[name]
            ax.scatter([r["image_tokens"]], [r["accuracy"]["all"]], color=color, zorder=3, s=36, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Image tokens per turn (log scale)")
    ax.set_ylabel("Answer accuracy (all questions)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(
        f"Accuracy vs visual tokens ({model.split('/')[-1]}); numbers = image budget per turn", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["gate", "requests", "score"])
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--tune-episodes", type=int, default=20)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--change-thr", type=float, default=GateParams().change_thr)
    ap.add_argument("--stable-thr", type=float, default=GateParams().stable_thr)
    ap.add_argument(
        "--tag", default="", help="score: read results/raw/visual_eval/<tag>/ and write *_<tag> outputs"
    )
    a = ap.parse_args()
    {"gate": cmd_gate, "requests": cmd_requests, "score": cmd_score}[a.step](a)


if __name__ == "__main__":
    main()
