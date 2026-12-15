"""Visual buffering: decide which webcam frames are worth keeping, and which to send to the VLM.

The client sends JPEG frames at 2-5 fps. Most of them repeat the previous one (a person
talking in front of a still room), so sending them all would waste image tokens and GPU
time, and sending only the latest one loses anything that happened a few seconds ago
("what was I holding before?"). The pipeline here:

1. **Thumbnail** (`Thumb`): each JPEG is decoded at reduced size (libjpeg DCT scaling,
   under 1 ms), converted to 64x48 grayscale and normalised to zero mean and fixed
   contrast, so auto-exposure and dimming lights cancel out.
2. **Change score** (`change`): the fraction of thumbnail pixels with no match within
   `pixel_thr` grey levels anywhere in a (2r+1)^2 neighbourhood of the other thumbnail
   (r = 2 px = 20 px of a 640 px frame). A person swaying or nodding moves edges by a
   pixel or two, which still find a match; a card held up brings content that has no
   match nearby. A plain pixel-by-pixel difference counted the sway as change (first
   test: 5 redundant keyframes per 30 s episode).
3. **Gate** (`FrameGate`): a frame becomes a keyframe when it differs from the last
   keyframe by more than `change_thr` *and* the picture has settled (it differs little
   from the previous frame), so we keep the card in focus, not the blur of it being raised.
   If it never settles, the frame is kept after `settle_max_ms` anyway. A change that
   reverts before settling (a hand passing) is ignored. A heartbeat keyframe every
   `heartbeat_s` keeps the buffer current during slow drift.
4. **Buffer** (`KeyframeBuffer`): the last K keyframes, each already resized for the VLM
   (max side 448 px). A new keyframe that repeats an older one (`is_repeat`) replaces it
   and inherits its repeat count, so the buffer holds distinct scene states and knows which
   ones keep coming back (the person alone between two things they showed).
5. **Selection** (`select_frames`): at turn time, the latest frame plus up to M-1
   keyframes: states that repeat the latest frame are skipped, states seen only once come
   before recurring ones (a recurring state is background), then the most recent one, then
   the oldest one, then by recency. A still scene therefore costs one image.

   Why not "most different first": next to a held card, the most different frame is the
   empty scene, and two different cards held in the same place look alike at thumbnail
   scale. `is_repeat` therefore needs both a low thumbnail change and a low difference in
   the *region that made each frame a keyframe* (`Frame.region`), compared at 160x120
   with a small alignment search; on the tuning episodes this caught 83 % of repeated
   states and merged 0.5 % of different ones.

`uniform_frames` and `all_frames` are the baselines used by bench/visual_eval.py.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from ..events import EventBus, KeyframeAdded, SpeechEnded, VideoIn, VisualSelection, now_ns
from ..metrics.timing import JsonlSink

log = logging.getLogger("ingest.frames")

THUMB_W, THUMB_H = 64, 48
VLM_MAX_SIDE = 448


# ---------------------------------------------------------------- thumbnails and scores
SHIFT_R = 2  # neighbourhood radius in thumbnail pixels for the motion-tolerant difference
CONTRAST = 50.0  # thumbnails are scaled to this standard deviation (grey levels)


@dataclass(slots=True)
class Thumb:
    gray: np.ndarray  # float32 (THUMB_H, THUMB_W), zero mean, std CONTRAST
    width: int  # original frame size
    height: int


def make_thumb(jpeg: bytes) -> Thumb:
    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    im.draft("L", (THUMB_W * 2, THUMB_H * 2))  # decode at 1/2..1/8 scale: much faster than a full decode
    g = np.asarray(im.convert("L").resize((THUMB_W, THUMB_H), Image.Resampling.BILINEAR), dtype=np.float32)
    g = g - g.mean()
    return Thumb(gray=g * (CONTRAST / max(float(g.std()), 4.0)), width=w, height=h)


def _unmatched(a: np.ndarray, b: np.ndarray, thr: float, r: int) -> float:
    """Fraction of pixels of a with no pixel of b within thr in a (2r+1)^2 neighbourhood."""
    hh, ww = a.shape
    bp = np.pad(b, r, mode="edge")
    best = np.full(a.shape, np.inf, dtype=np.float32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            np.minimum(best, np.abs(a - bp[dy : dy + hh, dx : dx + ww]), out=best)
    return float(np.mean(best > thr))


def change(a: Thumb, b: Thumb, pixel_thr: float = 24.0, r: int = SHIFT_R) -> float:
    """Motion-tolerant change between two thumbnails, 0..1 (symmetric)."""
    return max(_unmatched(a.gray, b.gray, pixel_thr, r), _unmatched(b.gray, a.gray, pixel_thr, r))


DETAIL_W, DETAIL_H = 160, 120


def make_detail(jpeg: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("L", (DETAIL_W * 2, DETAIL_H * 2))
    g = np.asarray(im.convert("L").resize((DETAIL_W, DETAIL_H), Image.Resampling.BILINEAR), dtype=np.float32)
    g = g - g.mean()
    return g * (CONTRAST / max(float(g.std()), 4.0))


def changed_region(
    a: Thumb, b: Thumb, pixel_thr: float = 24.0, r: int = SHIFT_R
) -> tuple[int, int, int, int] | None:
    """Bounding box (in DETAIL coords) of the thumbnail pixels of a with no match in b."""
    hh, ww = a.gray.shape
    bp = np.pad(b.gray, r, mode="edge")
    best = np.full(a.gray.shape, np.inf, dtype=np.float32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            np.minimum(best, np.abs(a.gray - bp[dy : dy + hh, dx : dx + ww]), out=best)
    ys, xs = np.nonzero(best > pixel_thr)
    if len(ys) < 3:
        return None
    sy, sx = DETAIL_H / hh, DETAIL_W / ww
    return (
        max(0, int(ys.min() * sy) - 2),
        min(DETAIL_H, int((ys.max() + 1) * sy) + 2),
        max(0, int(xs.min() * sx) - 2),
        min(DETAIL_W, int((xs.max() + 1) * sx) + 2),
    )


def region_diff(x: Frame, y: Frame, s: int = 2, thr: float = 30.0) -> float:
    """Fraction of differing pixels inside the union of both frames' changed regions, at
    DETAIL resolution, minimised over shifts of up to s px (hand jitter)."""
    boxes = [b for b in (x.region, y.region) if b is not None]
    if boxes:
        y0, y1 = min(b[0] for b in boxes), max(b[1] for b in boxes)
        x0, x1 = min(b[2] for b in boxes), max(b[3] for b in boxes)
    else:
        y0, y1, x0, x1 = 0, DETAIL_H, 0, DETAIL_W
    a, b = x.detail, y.detail
    best = 1.0
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            ya, yb = max(y0, y0 + dy, 0), min(y1, y1 + dy, DETAIL_H)
            xa, xb = max(x0, x0 + dx, 0), min(x1, x1 + dx, DETAIL_W)
            if yb - ya < 4 or xb - xa < 4:
                continue
            d = np.abs(a[ya:yb, xa:xb] - b[ya - dy : yb - dy, xa - dx : xb - dx])
            best = min(best, float(np.mean(d > thr)))
    return best


def ensure_detail(f: Frame) -> None:
    if f.detail is None:
        f.detail = make_detail(f.jpeg)


def is_repeat(a: Frame, b: Frame, thumb_thr: float = 0.01, region_thr: float = 0.05) -> bool:
    """True if two frames show the same scene state (see the module doc)."""
    if change(a.thumb, b.thumb) >= thumb_thr:
        return False
    ensure_detail(a)
    ensure_detail(b)
    return region_diff(a, b) < region_thr


def resize_jpeg(jpeg: bytes, max_side: int = VLM_MAX_SIDE, quality: int = 85) -> tuple[bytes, int, int]:
    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    if max(w, h) <= max_side:
        return jpeg, w, h
    s = max_side / max(w, h)
    im = im.convert("RGB").resize((round(w * s), round(h * s)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), im.width, im.height


def qwen_vl_image_tokens(
    w: int, h: int, factor: int = 32, min_pixels: int = 64 * 32 * 32, max_pixels: int = 16384 * 32 * 32
) -> int:
    """Image tokens for Qwen2.5/3-VL: sides rounded to multiples of `factor` (patch 16 x merge 2)."""
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = (h * w / max_pixels) ** 0.5
        hb, wb = int(h / beta // factor) * factor, int(w / beta // factor) * factor
    elif hb * wb < min_pixels:
        beta = (min_pixels / (h * w)) ** 0.5
        hb, wb = int(-(-h * beta // factor)) * factor, int(-(-w * beta // factor)) * factor
    return (hb // factor) * (wb // factor)


# ---------------------------------------------------------------- gate
@dataclass
class GateParams:
    change_thr: float = 0.06  # fraction of thumbnail pixels changed vs the last keyframe
    stable_thr: float = 0.01  # ... vs the previous frame, to count as settled (tuning sweep)
    pixel_thr: float = 24.0
    settle_max_ms: float = 1500.0
    heartbeat_s: float = 10.0


Reason = Literal["first", "change", "unsettled", "heartbeat"]


@dataclass(slots=True)
class Frame:
    id: int  # client seq
    t_ms: float  # client timestamp (ms)
    thumb: Thumb
    jpeg: bytes  # as received
    server_ns: int = 0
    vlm_jpeg: bytes | None = None  # resized for the VLM (keyframes are prepared when kept)
    vlm_size: tuple[int, int] = (0, 0)
    reason: str = ""
    score: float = 0.0
    region: tuple[int, int, int, int] | None = (
        None  # (y0, y1, x0, x1) in DETAIL coords: what changed vs the previous keyframe
    )
    detail: np.ndarray | None = None  # DETAIL_H x DETAIL_W normalised grey, computed for keyframes
    repeats: int = 0  # how many earlier keyframes this one replaced as a repeat


class FrameGate:
    def __init__(self, params: GateParams | None = None) -> None:
        self.p = params or GateParams()
        self.key: Frame | None = None
        self.prev: Frame | None = None
        self.pending_since: float | None = None
        self.last_score = 0.0

    def feed(self, f: Frame) -> Reason | None:
        """Returns why `f` should become a keyframe, or None."""
        p = self.p
        prev, self.prev = self.prev, f
        if self.key is None:
            return self._keep(f, "first", 1.0)
        d_key = change(f.thumb, self.key.thumb, p.pixel_thr)
        d_prev = change(f.thumb, prev.thumb, p.pixel_thr) if prev is not None else 1.0
        self.last_score = d_key
        if self.pending_since is None:
            if d_key > p.change_thr:
                self.pending_since = f.t_ms
                if d_prev <= p.stable_thr:  # changed between two frames and already still
                    return self._keep(f, "change", d_key)
            elif f.t_ms - self.key.t_ms >= p.heartbeat_s * 1000:
                return self._keep(f, "heartbeat", d_key)
            return None
        if d_key <= p.change_thr / 2:  # went back to the keyframe: a passing hand, not a new scene
            self.pending_since = None
            return None
        if d_prev <= p.stable_thr:
            return self._keep(f, "change", d_key)
        if f.t_ms - self.pending_since >= p.settle_max_ms:
            return self._keep(f, "unsettled", d_key)
        return None

    def _keep(self, f: Frame, reason: Reason, score: float) -> Reason:
        if reason == "heartbeat":  # same state refreshed: its content is where the last change was
            f.region = self.key.region
        else:
            f.region = (
                changed_region(f.thumb, self.key.thumb, self.p.pixel_thr) if self.key is not None else None
            )
        self.key = f
        self.pending_since = None
        f.reason, f.score = reason, round(score, 4)
        return reason


# ---------------------------------------------------------------- buffer and selection
class KeyframeBuffer:
    """The last `size` distinct keyframes; see the module doc."""

    def __init__(self, size: int = 8) -> None:
        self.keyframes: deque[Frame] = deque(maxlen=size)
        self.latest: Frame | None = None
        self.replaced = 0

    def add_keyframe(self, f: Frame) -> None:
        ensure_detail(f)
        keep = []
        for k in self.keyframes:
            if is_repeat(k, f):
                # a heartbeat refreshes a long-held state; it is not that state coming back
                f.repeats += k.repeats + (0 if f.reason == "heartbeat" else 1)
                self.replaced += 1
            else:
                keep.append(k)
        self.keyframes.clear()
        self.keyframes.extend(keep)
        self.keyframes.append(f)


@dataclass
class SelectParams:
    budget: int = 3  # images per turn, including the latest frame
    max_age_s: float = 60.0
    same_state_thr: float = (
        0.06  # = the gate's change_thr: below it, the latest frame is still the last keyframe's state
    )


def select_frames(buf: KeyframeBuffer, now_ms: float, p: SelectParams) -> list[Frame]:
    """Latest frame + up to budget-1 keyframes (see the module doc); returned oldest first."""
    latest = buf.latest
    if latest is None:
        return []
    last = buf.keyframes[-1] if buf.keyframes else None
    if latest.region is None and last is not None:
        latest.region = last.region  # compare where the last change happened
    # the gate saw no new scene since the last keyframe, so that keyframe shows what the latest frame shows
    same_as_last = last is not None and change(latest.thumb, last.thumb) < p.same_state_thr
    cands = [
        k
        for k in buf.keyframes
        if k.id != latest.id
        and now_ms - k.t_ms <= p.max_age_s * 1000
        and not (k is last and same_as_last)
        and not is_repeat(k, latest)
    ]
    unique = sorted((k for k in cands if k.repeats == 0), key=lambda k: -k.t_ms)
    recurring = sorted((k for k in cands if k.repeats > 0), key=lambda k: -k.t_ms)
    order = []
    if unique:
        order.append(unique[0])  # the most recent thing shown
        if len(unique) > 1:
            order.append(unique[-1])  # the oldest one still in the window
        order += unique[1:-1]
    order += recurring
    chosen = [latest] + order[: max(0, p.budget - 1)]
    return sorted(chosen, key=lambda f: f.t_ms)


def uniform_frames(frames: list[Frame], now_ms: float, budget: int, window_s: float) -> list[Frame]:
    """Baseline: `budget` frames evenly spaced over the window, the last one being the latest."""
    win = [f for f in frames if now_ms - f.t_ms <= window_s * 1000]
    if not win:
        return []
    if budget >= len(win):
        return win
    idx = np.linspace(len(win) - 1, 0, budget).round().astype(int)[::-1]
    return [win[i] for i in sorted(set(idx.tolist()))]


def all_frames(frames: list[Frame], now_ms: float, window_s: float) -> list[Frame]:
    return [f for f in frames if now_ms - f.t_ms <= window_s * 1000]


# ---------------------------------------------------------------- stage
@dataclass
class VisualStats:
    frames_in: int = 0
    keyframes: int = 0
    reasons: dict = field(default_factory=dict)
    decode_errors: int = 0
    gate_ms_total: float = 0.0
    selections: int = 0
    images_selected: int = 0
    tokens_selected: int = 0


class VisualStage:
    """VideoIn -> KeyframeAdded; SpeechEnded -> VisualSelection (what would go to the VLM).

    Thumbnails and resizes run in a worker thread so JPEG work never blocks the loop.
    """

    def __init__(
        self,
        bus: EventBus,
        gate: GateParams | None = None,
        select: SelectParams | None = None,
        buffer_size: int = 8,
        sink: JsonlSink | None = None,
    ) -> None:
        self.bus = bus
        self.sub = bus.subscribe(VideoIn, SpeechEnded, name="visual", maxsize=256)  # full: drop oldest
        self.gate = FrameGate(gate)
        self.select_params = select or SelectParams()
        self.buf = KeyframeBuffer(buffer_size)
        self.sink = sink
        self.stats = VisualStats()
        self.auto_select = (
            True  # publish a selection at every SpeechEnded (off when the orchestrator selects)
        )

    async def run(self) -> None:
        async for ev in self.sub:
            if isinstance(ev, VideoIn):
                await self._on_frame(ev)
            elif isinstance(ev, SpeechEnded):
                self._on_turn(ev)

    async def _on_frame(self, ev: VideoIn) -> None:
        t0 = now_ns()
        try:
            thumb = await asyncio.to_thread(make_thumb, ev.jpeg)
        except (OSError, ValueError, SyntaxError):  # corrupt frame: count it, keep going
            self.stats.decode_errors += 1
            return
        f = Frame(id=ev.seq, t_ms=ev.client_ts, thumb=thumb, jpeg=ev.jpeg, server_ns=ev.t_ns)
        self.stats.frames_in += 1
        self.buf.latest = f
        reason = self.gate.feed(f)
        if reason is not None:
            f.vlm_jpeg, w, h = await asyncio.to_thread(resize_jpeg, f.jpeg)
            f.vlm_size = (w, h)
            await asyncio.to_thread(ensure_detail, f)
            self.buf.add_keyframe(f)
            self.stats.keyframes += 1
            self.stats.reasons[reason] = self.stats.reasons.get(reason, 0) + 1
            thumb_jpeg, _, _ = await asyncio.to_thread(resize_jpeg, f.jpeg, 160, 70)
            self.bus.publish(
                KeyframeAdded(
                    frame_id=f.id, client_ts=f.t_ms, reason=reason, score=f.score, thumb_jpeg=thumb_jpeg
                )
            )
            if self.sink:
                self.sink.write("keyframe", frame_id=f.id, client_ts=f.t_ms, reason=reason, score=f.score)
        self.stats.gate_ms_total += (now_ns() - t0) / 1e6

    async def select_now(self, speech_end_sample: int = 0) -> list[tuple[bytes, float, int]]:
        """The images for a turn starting now: [(jpeg for the VLM, age in s, image tokens)], oldest first."""
        if self.buf.latest is None:
            return []
        t0 = now_ns()
        frames = select_frames(self.buf, self.buf.latest.t_ms, self.select_params)
        now = self.buf.latest.t_ms
        out = []
        for f in frames:
            if f.vlm_jpeg is None:  # the latest frame is resized on demand
                f.vlm_jpeg, w, h = await asyncio.to_thread(resize_jpeg, f.jpeg)
                f.vlm_size = (w, h)
            out.append((f.vlm_jpeg, round((now - f.t_ms) / 1000, 2), qwen_vl_image_tokens(*f.vlm_size)))
        self.stats.selections += 1
        self.stats.images_selected += len(out)
        self.stats.tokens_selected += sum(tok for _, _, tok in out)
        sel = VisualSelection(
            frame_ids=[f.id for f in frames],
            ages_s=[a for _, a, _ in out],
            image_tokens=sum(tok for _, _, tok in out),
            frames_seen=self.stats.frames_in,
            select_ms=round((now_ns() - t0) / 1e6, 3),
            speech_end_sample=speech_end_sample,
        )
        self.bus.publish(sel)
        if self.sink:
            self.sink.write("visual_selection", **{k: v for k, v in asdict(sel).items() if k != "t_ns"})
        return out

    def _on_turn(self, ev: SpeechEnded) -> None:
        if not self.auto_select or self.buf.latest is None:
            return
        t0 = now_ns()
        frames = select_frames(self.buf, self.buf.latest.t_ms, self.select_params)
        tokens = 0
        for f in frames:
            w, h = f.vlm_size if f.vlm_jpeg else _scaled(f.thumb.width, f.thumb.height)
            tokens += qwen_vl_image_tokens(w, h)
        self.stats.selections += 1
        self.stats.images_selected += len(frames)
        self.stats.tokens_selected += tokens
        now = self.buf.latest.t_ms
        sel = VisualSelection(
            frame_ids=[f.id for f in frames],
            ages_s=[round((now - f.t_ms) / 1000, 2) for f in frames],
            image_tokens=tokens,
            frames_seen=self.stats.frames_in,
            select_ms=round((now_ns() - t0) / 1e6, 3),
            speech_end_sample=ev.end_sample,
        )
        self.bus.publish(sel)
        if self.sink:
            self.sink.write("visual_selection", **{k: v for k, v in asdict(sel).items() if k != "t_ns"})

    def summary(self) -> dict:
        s = self.stats
        return {
            "frames_in": s.frames_in,
            "keyframes": s.keyframes,
            "kept_pct": round(100 * s.keyframes / s.frames_in, 1) if s.frames_in else 0.0,
            "reasons": s.reasons,
            "gate_ms_avg": round(s.gate_ms_total / s.frames_in, 2) if s.frames_in else 0.0,
            "selections": s.selections,
            "images_per_turn": round(s.images_selected / s.selections, 2) if s.selections else 0.0,
            "tokens_per_turn": round(s.tokens_selected / s.selections) if s.selections else 0,
        }


def _scaled(w: int, h: int, max_side: int = VLM_MAX_SIDE) -> tuple[int, int]:
    s = min(1.0, max_side / max(w, h))
    return round(w * s), round(h * s)
