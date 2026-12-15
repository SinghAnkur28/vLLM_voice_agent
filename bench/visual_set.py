"""Synthetic webcam episodes with exact ground truth, for the visual-buffering benchmark.

    python -m bench.visual_set --episodes 40 --out data/visual_eval

Each episode is 30 s of 640x480 frames at 10 fps (subsampled to 2 or 5 fps by the eval), rendered like the real client's input:
a person in front of a room, swaying and talking (benign motion), camera noise, slow
exposure drift, and JPEG at quality 70. The person holds up a sequence of cards:

  word    a word in capitals ("What word is on the card?")
  shape   a coloured shape on white ("What colour and shape?")
  dots    1-6 dots ("How many dots?")

Cards slide in, are held 3-6 s, and slide out or are swapped; the last one is still held
at the end. Distractors that should not produce keyframes: leaning far to one side, a
hand waving past the camera, the lights dimming.

Per frame the generator records which card is fully visible, so frame selection can be
scored without a model (does the selection contain each card?) and with one (bench/
visual_eval.py asks a VLM questions about the current, previous and first card, and how
many cards were shown).

Output per episode: frames/NNNNNN_MMMMMMM.jpg (index, ms; the same naming as recorded
clips) and episode.json with the cards, distractors, per-frame truth and questions.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 480
FPS = 10  # rendered rate; the eval subsamples to the client's 2 or 5 fps

WORDS = [
    "APPLE", "RIVER", "CANDLE", "TIGER", "PIANO", "ROCKET", "GARDEN", "LEMON", "BRIDGE", "WINDOW",
    "PENCIL", "CASTLE", "ORANGE", "TURTLE", "HAMMER", "SPOON", "CAMERA", "BASKET", "ISLAND", "JACKET",
    "MIRROR", "TOMATO", "VIOLIN", "WALLET", "ZEBRA", "BUTTON", "FOREST", "PLANET", "SOCKET", "TICKET",
]  # fmt: skip
COLORS = {
    "red": (220, 30, 30),
    "blue": (30, 70, 220),
    "green": (30, 160, 60),
    "yellow": (240, 200, 0),
    "purple": (130, 40, 170),
    "orange": (245, 120, 0),
    "black": (20, 20, 20),
}
SHAPES = ["circle", "square", "triangle", "star", "diamond"]
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


@dataclass
class Card:
    id: int
    kind: str  # word | shape | dots
    value: dict  # {"word"} | {"shape", "color"} | {"n"}
    t_in: float  # starts entering
    t_out: float  # starts leaving (or end of episode)
    keywords: list[list[str]] = field(default_factory=list)  # all groups must match, any word per group

    def describe(self) -> str:
        v = self.value
        return {
            "word": lambda: f"the word {v['word']}",
            "shape": lambda: f"a {v['color']} {v['shape']}",
            "dots": lambda: f"{v['n']} dots",
        }[self.kind]()


def card_keywords(kind: str, v: dict) -> list[list[str]]:
    if kind == "word":
        return [[v["word"].lower()]]
    if kind == "shape":
        shape = {"square": ["square", "rectangle"], "diamond": ["diamond", "rhombus"]}.get(
            v["shape"], [v["shape"]]
        )
        return [[v["color"]], shape]
    return [[str(v["n"]), NUMBER_WORDS[v["n"]]]]


# ---------------------------------------------------------------- drawing
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def draw_star(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill) -> None:
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def render_card(card: Card, rng: np.random.Generator) -> Image.Image:
    cw, ch = 230, 170
    im = Image.new("RGB", (cw, ch), (250, 250, 248))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, cw - 1, ch - 1], outline=(120, 120, 120), width=3)
    v = card.value
    if card.kind == "word":
        f = font(46 if len(v["word"]) <= 6 else 40)
        bb = d.textbbox((0, 0), v["word"], font=f)
        d.text(
            ((cw - (bb[2] - bb[0])) / 2 - bb[0], (ch - (bb[3] - bb[1])) / 2 - bb[1]),
            v["word"],
            fill=(15, 15, 15),
            font=f,
        )
    elif card.kind == "shape":
        c, r, cx, cy = COLORS[v["color"]], 55, cw / 2, ch / 2
        s = v["shape"]
        if s == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
        elif s == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=c)
        elif s == "triangle":
            d.polygon([(cx, cy - r), (cx + r * 1.1, cy + r * 0.85), (cx - r * 1.1, cy + r * 0.85)], fill=c)
        elif s == "star":
            draw_star(d, cx, cy + 5, r * 1.15, c)
        else:  # diamond
            d.polygon(
                [(cx, cy - r * 1.1), (cx + r * 0.8, cy), (cx, cy + r * 1.1), (cx - r * 0.8, cy)], fill=c
            )
    else:  # dots: placed on a jittered 3x2 grid so they never touch
        cells = [(x, y) for y in (0, 1) for x in (0, 1, 2)]
        for i in rng.permutation(6)[: v["n"]]:
            gx, gy = cells[i]
            cx = 45 + gx * 70 + rng.uniform(-8, 8)
            cy = 50 + gy * 70 + rng.uniform(-8, 8)
            d.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(15, 15, 15))
    angle = float(rng.uniform(-6, 6))
    return _rotate(im, angle)


def _rotate(im: Image.Image, angle: float) -> Image.Image:
    rgba = im.convert("RGBA")
    return rgba.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)


@dataclass
class Scene:
    wall: tuple
    floor: tuple
    props: list  # (box, color)
    skin: tuple
    hair: tuple
    shirt: tuple
    texture: np.ndarray


def make_scene(rng: np.random.Generator) -> Scene:
    def col(lo, hi):
        return tuple(int(x) for x in rng.integers(lo, hi, 3))

    props = []
    for _ in range(int(rng.integers(2, 5))):
        x0, y0 = int(rng.integers(0, W - 120)), int(rng.integers(20, 300))
        props.append(
            ((x0, y0, x0 + int(rng.integers(60, 200)), y0 + int(rng.integers(40, 160))), col(40, 230))
        )
    skins = [(241, 194, 167), (224, 172, 125), (198, 134, 86), (141, 85, 54), (95, 60, 40)]
    return Scene(
        wall=col(150, 235),
        floor=col(60, 140),
        props=props,
        skin=skins[int(rng.integers(len(skins)))],
        hair=col(10, 90),
        shirt=col(20, 220),
        texture=rng.normal(0, 6, (H, W, 1)).astype(np.float32),
    )


def render_background(sc: Scene) -> Image.Image:
    im = Image.new("RGB", (W, H), sc.wall)
    d = ImageDraw.Draw(im)
    d.rectangle([0, int(H * 0.78), W, H], fill=sc.floor)
    for box, c in sc.props:
        d.rectangle(box, fill=c)
    arr = np.asarray(im, dtype=np.float32) + sc.texture
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- episode
@dataclass
class Episode:
    id: str
    seed: int
    duration_s: float
    fps: int
    cards: list[Card]
    distractors: list[dict]
    frames: list[dict]  # per frame: {i, t_ms, card (fully visible id or None)}
    questions: list[dict]


def plan_episode(eid: str, seed: int, duration: float = 30.0) -> tuple[Episode, Scene, np.random.Generator]:
    rng = np.random.default_rng(seed)
    scene = make_scene(rng)
    cards: list[Card] = []
    t = float(rng.uniform(1.5, 3.0))
    n_cards = int(rng.integers(3, 5))
    used_words: set[str] = set()
    for i in range(n_cards):
        kind = ["word", "shape", "dots"][int(rng.integers(3))]
        if kind == "word":
            w = str(rng.choice([w for w in WORDS if w not in used_words]))
            used_words.add(w)
            value = {"word": w}
        elif kind == "shape":
            value = {"shape": str(rng.choice(SHAPES)), "color": str(rng.choice(list(COLORS)))}
        else:
            value = {"n": int(rng.integers(1, 7))}
        t_out = t + 0.4 + float(rng.uniform(3.0, 6.0))
        t_next = t_out + 0.4 + float(rng.uniform(1.0, 3.0))
        # the last card is still held at the end and settled for >= 2.5 s; stop when no room is left
        last = i == n_cards - 1 or t_next > duration - 3.0
        if last:
            t_out = duration + 1
        cards.append(
            Card(
                id=i,
                kind=kind,
                value=value,
                t_in=round(t, 2),
                t_out=round(t_out, 2),
                keywords=card_keywords(kind, value),
            )
        )
        if last:
            break
        t = t_next
    if (
        cards[-1].t_in > duration - 3.0
    ):  # too late to be the "current" card: drop it, the previous one stays up
        cards.pop()
        cards[-1].t_out = duration + 1

    distractors = []
    for kind in rng.permutation(["lean", "wave", "dim"])[: int(rng.integers(1, 3))]:
        start = float(rng.uniform(2, duration - 6))
        distractors.append(
            {"kind": str(kind), "start": round(start, 2), "dur": round(float(rng.uniform(1.0, 2.5)), 2)}
        )

    last, prev, first = cards[-1], cards[-2] if len(cards) > 1 else None, cards[0]
    current_q = {
        "word": "What word is written on the card I'm holding?",
        "shape": "What colour and shape is on the card I'm holding?",
        "dots": "How many dots are on the card I'm holding?",
    }[last.kind]
    questions = [{"kind": "current", "question": current_q, "keywords": last.keywords, "card": last.id}]
    if prev is not None:
        questions.append(
            {
                "kind": "previous",
                "question": "What was on the card I showed you just before this one?",
                "keywords": prev.keywords,
                "card": prev.id,
            }
        )
    questions.append(
        {
            "kind": "first",
            "question": "What was on the first card I showed you?",
            "keywords": first.keywords,
            "card": first.id,
        }
    )
    n = len(cards)
    questions.append(
        {
            "kind": "count",
            "question": "How many different cards have I shown you so far, including this one? Answer with a number.",
            "keywords": [[str(n), NUMBER_WORDS[n]]],
            "card": None,
        }
    )
    ep = Episode(
        id=eid,
        seed=seed,
        duration_s=duration,
        fps=FPS,
        cards=cards,
        distractors=distractors,
        frames=[],
        questions=questions,
    )
    return ep, scene, rng


def card_offset(card: Card, t: float) -> float | None:
    """Vertical offset in px of a card at time t (0 = held in place), or None if not in view."""
    enter, leave = 0.4, 0.4
    if t < card.t_in or t >= card.t_out + leave:
        return None
    if t < card.t_in + enter:
        x = (t - card.t_in) / enter
        return 320 * (1 - (1 - (1 - x) ** 2))  # ease out from below
    if t >= card.t_out:
        x = (t - card.t_out) / leave
        return 320 * x**2
    return 0.0


def render_episode(ep: Episode, scene: Scene, rng: np.random.Generator, out: Path | None) -> list[bytes]:
    bg = render_background(scene)
    card_imgs = {c.id: render_card(c, rng) for c in ep.cards}
    phase = rng.uniform(0, 2 * math.pi, 3)
    sway_f = rng.uniform(0.15, 0.35)
    jpegs = []
    n = int(ep.duration_s * ep.fps)
    for i in range(n):
        t = i / ep.fps
        im = bg.copy()
        d = ImageDraw.Draw(im)
        # person: sway, nod, talk; distractors add a lean or a passing hand
        dx = 12 * math.sin(2 * math.pi * sway_f * t + phase[0])
        dy = 4 * math.sin(2 * math.pi * 0.5 * t + phase[1])
        gain = 1.0 + 0.03 * math.sin(2 * math.pi * t / 20 + phase[2])
        wave_x = None
        for dist in ep.distractors:
            u = (t - dist["start"]) / dist["dur"]
            if 0 <= u <= 1:
                bump = math.sin(math.pi * u)
                if dist["kind"] == "lean":
                    dx += 70 * bump
                elif dist["kind"] == "dim":
                    gain *= 1 - 0.3 * min(1.0, 3 * bump)
                else:
                    wave_x = -150 + (W + 300) * u
        cx, cy = 260 + dx, 175 + dy
        d.polygon(
            [(cx - 150, H), (cx - 120, cy + 105), (cx + 120, cy + 105), (cx + 150, H)], fill=scene.shirt
        )
        d.rectangle([cx - 28, cy + 60, cx + 28, cy + 110], fill=scene.skin)
        d.ellipse([cx - 62, cy - 80, cx + 62, cy + 80], fill=scene.skin)
        d.chord([cx - 66, cy - 92, cx + 66, cy + 20], 180, 360, fill=scene.hair)
        for ex in (-24, 24):
            d.ellipse([cx + ex - 7, cy - 12, cx + ex + 7, cy + 2], fill=(30, 30, 30))
        mouth = 4 + 10 * abs(math.sin(2 * math.pi * 3.1 * t))
        d.rectangle([cx - 18, cy + 35, cx + 18, cy + 35 + mouth], fill=(120, 40, 40))
        visible = None
        for c in ep.cards:
            off = card_offset(c, t)
            if off is None:
                continue
            ci = card_imgs[c.id]
            jx, jy = 3 * math.sin(7 * t + c.id), 3 * math.cos(5 * t + c.id)
            x0, y0 = int(390 + jx), int(170 + off + jy)
            d.ellipse([x0 + 70, y0 + ci.height - 25, x0 + 160, y0 + ci.height + 45], fill=scene.skin)  # hand
            im.paste(ci, (x0, y0), ci)
            if off == 0.0:
                visible = c.id
        if wave_x is not None:
            d.ellipse([wave_x, 140, wave_x + 150, 330], fill=scene.skin)
        arr = np.asarray(im, dtype=np.float32) * gain + rng.normal(0, 4, (H, W, 3))
        frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        frame.save(buf, "JPEG", quality=70)
        jpegs.append(buf.getvalue())
        ep.frames.append({"i": i, "t_ms": round(t * 1000), "card": visible})
    if out is not None:
        fdir = out / ep.id / "frames"
        if (out / ep.id).exists():
            shutil.rmtree(out / ep.id)
        fdir.mkdir(parents=True)
        for f, jpg in zip(ep.frames, jpegs, strict=True):
            (fdir / f"{f['i']:06d}_{f['t_ms']:07d}.jpg").write_bytes(jpg)
        (out / ep.id / "episode.json").write_text(json.dumps(asdict(ep), indent=1) + "\n")
    return jpegs


def generate(n: int, out: Path, seed0: int = 1000) -> list[Episode]:
    eps = []
    for k in range(n):
        ep, scene, rng = plan_episode(f"ep{k:03d}", seed0 + k)
        render_episode(ep, scene, rng, out)
        eps.append(ep)
    return eps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "data/visual_eval"))
    a = ap.parse_args()
    out = Path(a.out)
    eps = generate(a.episodes, out, a.seed)
    cards = sum(len(e.cards) for e in eps)
    print(
        f"wrote {len(eps)} episodes, {cards} cards, {sum(len(e.questions) for e in eps)} questions to {out}"
    )


if __name__ == "__main__":
    main()
