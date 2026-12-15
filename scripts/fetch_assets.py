"""Download and verify the model files and test data this project uses.

    python scripts/fetch_assets.py models      # Silero VAD (2 MB)            -> .cache/models/
    python scripts/fetch_assets.py speech      # Parakeet ASR + Kokoro TTS    -> Hugging Face cache (~1.3 GB)
    python scripts/fetch_assets.py vad-data    # LibriSpeech dev-clean subset -> .cache/datasets/

Every download is checked against a pinned SHA-256 before use.

- Silero VAD v6.3 (MIT): the ONNX file inside the official `silero-vad` wheel on PyPI.
  The wheel's hash is PyPI's; we take the model only, not the package (it pulls in torch).
- LibriSpeech dev-clean (CC BY 4.0, Panayotov et al. 2015) from openslr.org: 337 MB
  archive (md5 matches openslr's md5sum.txt). We keep 3 utterances per speaker
  (40 speakers, 20 female / 20 male), about 15 MB, and delete the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
DOWNLOADS = CACHE / "downloads"
MODELS = CACHE / "models"
DATASETS = CACHE / "datasets"

SILERO = {
    "url": "https://files.pythonhosted.org/packages/45/e4/5b8e7edbd7dd64c56a5f2b6794cef3479a9cf6953cd369386a94e5a45f21/silero_vad-6.3-py3-none-any.whl",
    "sha256": "4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90",
    "member": "silero_vad/data/silero_vad.onnx",
    "member_sha256": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "out": MODELS / "silero_vad_v6.3.onnx",
}

DEV_CLEAN = {
    "url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "sha256": "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    "out": DATASETS / "librispeech_dev_clean_subset",
    "per_speaker": 3,
    "min_s": 3.0,
    "max_s": 15.0,
    "seed": 0,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, expect: str) -> Path:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    dest = DOWNLOADS / url.rsplit("/", 1)[-1]
    if dest.exists() and sha256(dest) == expect:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256(tmp)
    if got != expect:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {url}: got {got}, expected {expect}")
    tmp.rename(dest)
    return dest


def fetch_models() -> None:
    s = SILERO
    if s["out"].exists() and sha256(s["out"]) == s["member_sha256"]:
        print(f"ok  {s['out'].relative_to(ROOT)}")
        return
    whl = download(s["url"], s["sha256"])
    data = zipfile.ZipFile(whl).read(s["member"])
    if hashlib.sha256(data).hexdigest() != s["member_sha256"]:
        raise SystemExit("silero_vad.onnx inside the wheel has an unexpected hash")
    s["out"].parent.mkdir(parents=True, exist_ok=True)
    s["out"].write_bytes(data)
    whl.unlink()
    print(f"ok  {s['out'].relative_to(ROOT)} (from {whl.name})")


def fetch_vad_data(keep_archive: bool = False) -> None:
    import soundfile as sf

    d = DEV_CLEAN
    out: Path = d["out"]
    manifest = out / "manifest.json"
    if manifest.exists():
        print(
            f"ok  {out.relative_to(ROOT)} ({len(json.loads(manifest.read_text())['utterances'])} utterances)"
        )
        return
    archive = download(d["url"], d["sha256"])

    # pass 1: durations and transcripts for every utterance
    utts: dict[str, dict] = {}
    texts: dict[str, str] = {}
    gender: dict[str, str] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name
            if name.endswith("SPEAKERS.TXT"):
                for line in tar.extractfile(m).read().decode().splitlines():
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3 and not line.startswith(";"):
                        gender[parts[0]] = parts[1]
            elif name.endswith(".trans.txt"):
                for line in tar.extractfile(m).read().decode().splitlines():
                    uid, _, text = line.partition(" ")
                    texts[uid] = text
            elif name.endswith(".flac"):
                info = sf.info(io.BytesIO(tar.extractfile(m).read()))
                uid = Path(name).stem
                utts[uid] = {
                    "id": uid,
                    "speaker": uid.split("-")[0],
                    "duration_s": round(info.duration, 3),
                    "member": name,
                }

    # deterministic pick: per speaker, utterances in the duration range, seeded shuffle
    rng = random.Random(d["seed"])
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for u in sorted(utts.values(), key=lambda u: u["id"]):
        if d["min_s"] <= u["duration_s"] <= d["max_s"]:
            by_spk[u["speaker"]].append(u)
    chosen: dict[str, dict] = {}
    for spk in sorted(by_spk):
        pool = by_spk[spk]
        rng.shuffle(pool)
        for u in pool[: d["per_speaker"]]:
            chosen[u["member"]] = {**u, "gender": gender.get(spk, "?"), "text": texts.get(u["id"], "")}

    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            if m.name in chosen:
                (out / f"{chosen[m.name]['id']}.flac").write_bytes(tar.extractfile(m).read())
    rows = sorted(
        ({k: v for k, v in u.items() if k != "member"} for u in chosen.values()), key=lambda u: u["id"]
    )
    for r in rows:
        r["sha256"] = sha256(out / f"{r['id']}.flac")
    manifest.write_text(
        json.dumps(
            {
                "source": "LibriSpeech dev-clean, https://www.openslr.org/12 (CC BY 4.0)",
                "archive_sha256": d["sha256"],
                "selection": {k: d[k] for k in ("per_speaker", "min_s", "max_s", "seed")},
                "utterances": rows,
            },
            indent=1,
        )
        + "\n"
    )
    if not keep_archive:
        archive.unlink()
    spk = {r["speaker"] for r in rows}
    fem = len({r["speaker"] for r in rows if r["gender"] == "F"})
    total = sum(r["duration_s"] for r in rows)
    print(
        f"ok  {out.relative_to(ROOT)}: {len(rows)} utterances, {len(spk)} speakers ({fem} F), {total / 60:.1f} min"
    )


SPEECH = [  # (repo, revision, files): pinned Hugging Face revisions
    (
        "istupakov/parakeet-tdt-0.6b-v2-onnx",
        "109a6cdeeff6c99d6d0e487ae24cffdef58c3d84",
        ["config.json", "vocab.txt", "nemo128.onnx", "*.int8.onnx"],
    ),
    (
        "onnx-community/Kokoro-82M-v1.0-ONNX",
        "1939ad2a8e416c0acfeecc08a694d14ef25f2231",
        [
            "config.json",
            "tokenizer.json",
            "onnx/model.onnx",
            "voices/af_heart.bin",
            "voices/am_michael.bin",
            "voices/bf_emma.bin",
            "voices/am_adam.bin",
            "voices/af_bella.bin",
            "voices/bm_george.bin",
        ],
    ),
    (
        "hexgrad/Kokoro-82M",
        "f3ff3571791e39611d31c381e3a41a3af07b4987",
        ["config.json", "kokoro-v1_0.pth"],
    ),  # GPU worker only
]


def fetch_speech() -> None:
    """ASR (Parakeet int8 ONNX, ~0.6 GB) and TTS (Kokoro ONNX + PyTorch weights, ~0.7 GB) into the HF cache."""
    from huggingface_hub import snapshot_download

    for repo, rev, files in SPEECH:
        path = snapshot_download(repo, revision=rev, allow_patterns=files)
        print(
            f"ok  {repo}@{rev[:8]} -> {Path(path).relative_to(ROOT) if Path(path).is_relative_to(ROOT) else path}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["models", "speech", "vad-data", "all"])
    ap.add_argument("--keep-archive", action="store_true", help="keep the 337 MB LibriSpeech archive")
    a = ap.parse_args()
    if a.what in ("models", "all"):
        fetch_models()
    if a.what in ("speech", "all"):
        fetch_speech()
    if a.what in ("vad-data", "all"):
        fetch_vad_data(a.keep_archive)


if __name__ == "__main__":
    main()
