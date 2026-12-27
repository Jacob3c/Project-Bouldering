"""Make a share-ready recap video of one climb: 9:16, climber pop, route line, climb card.

    python -m boulder.render.recap data/raw/2026-12-12_MainRec_Yellow-V1-2_att01_send_tripod.mov
    python -m boulder.render.recap data/raw/*_tripod.mov          # several at once

Writes data/output/<video_id>_recap.mp4 (1080x1920, ready for Instagram Reels/Stories).

What it shows:
    - the climb only (climb_start_s..climb_end_s from metadata/attempts.csv, plus a little
      before and after), with the camera gently zooming in and following the climber
    - a graded, darkened-edge look, so the climber stands out
    - the climber "pops": the background loses most of its colour and some light, the
      climber keeps both. The body comes from MediaPipe's segmentation (if installed),
      else from comparing each frame with the empty wall (tripod clips only)
    - the route: the climber's line up the wall (smoothed chest path) drawn as it
      happens, a ring that grows and fades where each hand lands, and a dot left on
      every hold used; on a send it all turns green at the top
    - a card at the top: SENT or FELL, colour and grade, gym, wall style, date
    - at the end, a freeze frame with the stats: time on the wall, hand moves,
      share of time on straight arms (or the move you fell on)

No absolute score on purpose: the rules are not accurate enough for a public number yet
(see "Product direction" in the Flag Issues & Ideas doc).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boulder.ingest.attempts import LOG_PATH, parse_fall_move, parse_seconds, read_log
from boulder.ingest.autofill import AutofillConfig, count_hand_moves
from boulder.ingest.clip_name import parse_clip_name
from boulder.render.overlay import _open_writer
from boulder.transforms.metrics import _runs, _xy, joint_angle, to_wide

KEYPOINT_ROOT = Path("data/processed/keypoints")
OUTPUT_DIR = Path("data/output")
MODEL = "rtmpose-feet"

FONTS = [  # first one found is used
    "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
HOLD_COLOURS = {  # BGR, for the grade chip
    "black": (40, 40, 40), "blue": (220, 120, 30), "green": (80, 190, 60),
    "gray": (150, 150, 150), "orange": (30, 140, 255), "pink": (180, 120, 255),
    "purple": (190, 70, 140), "red": (50, 50, 230), "teal": (170, 170, 30),
    "white": (245, 245, 245), "yellow": (40, 220, 250),
}


@dataclass
class RecapConfig:
    width: int = 1080
    height: int = 1920
    zoom: float = 1.25            # how far the camera zooms in on the climber
    follow_s: float = 1.0         # camera smoothing; larger = calmer camera
    lead_s: float = 0.8           # video kept before the climb starts
    tail_s: float = 0.6           # and after it ends
    freeze_s: float = 2.5         # stats freeze frame at the end
    accent: tuple = (60, 200, 255)  # BGR, label colour on the cards (warm yellow-orange)
    bone: tuple = (225, 222, 214)   # BGR, outline while climbing: soft off-white
    finish: tuple = (120, 215, 110)  # BGR, outline once the top is reached: soft green
    finish_s: float = 0.5           # turn green this long before climb_end_s (sends only)
    fade_s: float = 0.3             # colour change takes this long
    glow: float = 0.45              # glow strength; 1 = full
    shrink: int = 4                 # body mask is found at 1/shrink size (speed)
    diff_thresh: float = 45.0       # colour difference from the empty wall = body
    mask_smooth: float = 0.5        # blend with last frame's mask; less flicker
    mask_source: str = "auto"       # "mediapipe" | "plate" | "auto" (MediaPipe if installed)
    mp_variant: str = "full"        # MediaPipe pose model: lite | full | heavy
    bg_saturation: float = 0.35     # background colour kept around the climber (0 = grey)
    bg_brightness: float = 0.7      # background brightness kept
    hold_ring_s: float = 0.6        # how long the ring around a new hold grows and fades
    route_px: int = 4               # route line thickness
    path_smooth_s: float = 0.8      # smoothing of the path drawn as the route
    trace_at: float = 0.3           # where the route line is attached: 0 = between the
                                    # shoulders, 1 = between the hips; 0.3 = chest
    min_conf: float = 0.4
    straight_deg: float = 150.0


# ---------------------------------------------------------------- data

def load_keypoints(video_id: str, root: Path = KEYPOINT_ROOT) -> pd.DataFrame:
    """The clip's keypoints (Parquet, or a CSV copy beside it)."""
    paths = sorted(root.glob(f"camera=*/model={MODEL}/{video_id}.*"),
                   key=lambda p: p.suffix != ".parquet")  # Parquet first
    for path in paths:
        try:
            if path.suffix == ".parquet":
                return pd.read_parquet(path)
        except ImportError:  # no Parquet engine: use the CSV copy if there is one
            continue
        if path.suffix == ".csv":
            return pd.read_csv(path)
    raise FileNotFoundError(f"no {MODEL} keypoints for {video_id}: run boulder.pose.run first")


def climb_info(video_id: str, log_path: Path = LOG_PATH) -> dict:
    """Name fields plus the log's climb window, wall style and fall move."""
    info = parse_clip_name(video_id)
    out = {"date": info.date, "gym": info.gym, "problem": info.problem,
           "outcome": info.outcome, "start": None, "end": None, "style": None, "fall": None}
    if log_path.exists():
        for rec in read_log(log_path).to_dict("records"):
            if parse_clip_name(rec["file_name"]).canonical_id == video_id:
                out.update(start=parse_seconds(rec["climb_start_s"]),
                           end=parse_seconds(rec["climb_end_s"]),
                           style=rec["wall_style"] or None,
                           fall=parse_fall_move(rec["fall_move"]) if rec["fall_move"] else None)
    return out


def climb_stats(wide: pd.DataFrame, start: float, end: float, cfg: RecapConfig) -> dict:
    """Time on the wall, hand moves and straight-arm share inside the climb."""
    t = wide["timestamp_ms"].to_numpy(float) / 1000
    inside = (t >= start) & (t <= end)
    angles = []
    for side in ("left", "right"):
        a = joint_angle(_xy(wide, f"{side}_shoulder"), _xy(wide, f"{side}_elbow"),
                        _xy(wide, f"{side}_wrist"))
        angles.append(a[inside])
    a = np.concatenate(angles)
    a = a[~np.isnan(a)]
    return {"time_s": end - start,
            "moves": count_hand_moves(wide, (start, end), AutofillConfig()),
            "straight": float((a >= cfg.straight_deg).mean()) if len(a) else float("nan")}


# ---------------------------------------------------------------- drawing helpers

def _font(size: int):
    from PIL import ImageFont
    for path in FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def text_layer(lines: list[tuple[str, int, tuple, tuple]], width: int, height: int
               ) -> np.ndarray:
    """RGBA picture of text lines: (text, size, (x, y), BGR colour)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for text, size, (x, y), (b, g, r) in lines:
        draw.text((x, y), text, font=_font(size), fill=(r, g, b, 255))
    rgba = np.array(img)
    return rgba[:, :, [2, 1, 0, 3]]  # to BGRA


def blend(frame: np.ndarray, layer: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend a BGRA layer onto the frame in place at (x, y)."""
    h = min(layer.shape[0], frame.shape[0] - y)
    w = min(layer.shape[1], frame.shape[1] - x)
    layer = layer[:h, :w]
    roi = frame[y:y + h, x:x + w]
    alpha = layer[:, :, 3:4].astype(np.uint16)
    roi[:] = ((layer[:, :, :3] * alpha + roi * (255 - alpha)) // 255).astype(np.uint8)


def panel(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, dark: float = 0.55) -> None:
    """Darken a rounded-ish box behind text so it reads on any wall."""
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - dark)).astype(np.uint8)


def grade_lut() -> np.ndarray:
    """A little more contrast and warmth: one 256-entry lookup per channel."""
    x = np.arange(256, dtype=np.float32) / 255
    s = 1 / (1 + np.exp(-(x - 0.5) * 6))           # S-curve
    s = (s - s.min()) / (s.max() - s.min())
    base = 0.55 * x + 0.45 * s
    lut = np.stack([base * 0.96, base, np.clip(base * 1.04, 0, 1)], axis=1)  # B, G, R
    return (lut * 255).astype(np.uint8).reshape(256, 1, 3)


def vignette(width: int, height: int, strength: float = 0.45) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    d = np.sqrt(((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2)
    mask = 1 - strength * np.clip(d - 0.35, 0, 1) ** 1.5
    return cv2.merge([(mask * 255).astype(np.uint8)] * 3)


def smooth(values: np.ndarray, t: np.ndarray, seconds: float) -> np.ndarray:
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 30.0
    span = max(int(seconds * fps), 1)
    s = pd.Series(values).interpolate(limit_direction="both")
    return s.rolling(span, center=True, min_periods=1).mean().to_numpy()


# ---------------------------------------------------------------- body outline

def background_plate(cap: cv2.VideoCapture, shrink: int, samples: int = 31) -> np.ndarray:
    """The empty wall: median of frames spread over the clip (tripod only).

    The climber is in a different place in each sample, so the median keeps the wall.
    """
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in np.linspace(0, max(n - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.resize(f, None, fx=1 / shrink, fy=1 / shrink,
                                     interpolation=cv2.INTER_AREA))
    plate = np.median(np.stack(frames), axis=0).astype(np.uint8)
    return cv2.GaussianBlur(plate, (5, 5), 0).astype(np.float32) + 1


def body_mask(small: np.ndarray, plate: np.ndarray, region: np.ndarray,
              cfg: "RecapConfig") -> np.ndarray:
    """Climber mask at small size: what differs from the empty wall, minus shadows.

    `region` (255 inside) limits it to around the climber's pose, so other people
    and moving shadows elsewhere are ignored. Keeps the biggest piece.
    """
    f = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32) + 1
    ratio = f / plate
    diff = np.abs(f - plate).sum(axis=2)
    lum = ratio.mean(axis=2)
    chroma = np.abs(ratio - lum[..., None]).max(axis=2)
    shadow = (lum > 0.35) & (lum < 0.92) & (chroma < 0.08)  # darker, same colour
    fg = ((diff > cfg.diff_thresh) & ~shadow).astype(np.uint8) * 255
    fg = cv2.bitwise_and(fg, region)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        fg = ((labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)
    return fg


def pose_region(wide: pd.DataFrame, i: int, joints: set, shape: tuple, shrink: int,
                pad: int) -> np.ndarray:
    """255 inside the convex hull of the pose points (grown by `pad` px), at small size."""
    region = np.zeros(shape, np.uint8)
    pts = [(wide[f"{j}_x"].iat[i], wide[f"{j}_y"].iat[i]) for j in joints]
    pts = np.array([p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])], np.float32)
    if len(pts) >= 3:
        hull = cv2.convexHull(pts / shrink).astype(np.int32)
        cv2.fillConvexPoly(region, hull, 255)
        region = cv2.dilate(region, np.ones((pad, pad), np.uint8))
    return region


class MediaPipeMasker:
    """Body mask from MediaPipe's pose model (its segmentation output), full frame size."""

    def __init__(self, variant: str = "full"):
        import mediapipe as mp  # only needed for this mask source

        from boulder.pose.mediapipe_backend import ensure_model
        self._mp = mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model(variant))),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1, output_segmentation_masks=True)
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1

    def __call__(self, frame_bgr: np.ndarray, t_s: float) -> np.ndarray | None:
        ms = max(int(t_s * 1000), self._last_ms + 1)  # timestamps must increase
        self._last_ms = ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ms)
        if not result.segmentation_masks:
            return None
        return result.segmentation_masks[0].numpy_view().astype(np.float32) * 255


def pick_mask_source(cfg: "RecapConfig"):
    """MediaPipe masker, or None to use the empty-wall (plate) method."""
    if cfg.mask_source in ("mediapipe", "auto"):
        try:
            return MediaPipeMasker(cfg.mp_variant)
        except ImportError:
            if cfg.mask_source == "mediapipe":
                raise
    return None


def hand_holds(wide: pd.DataFrame, window: tuple[float, float]) -> list[tuple]:
    """Every hold a hand settles on during the climb: (time_s, side, x_px, y_px).

    Same settle rule as autofill's move count (smoothed wrist, still for a moment),
    but the start holds are kept too, so the route line begins at the start.
    """
    cfg = AutofillConfig()
    t = wide["timestamp_ms"].to_numpy(float) / 1000
    sh = (_xy(wide, "left_shoulder") + _xy(wide, "right_shoulder")) / 2
    hp = (_xy(wide, "left_hip") + _xy(wide, "right_hip")) / 2
    tl = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 30.0
    span = max(int(round(cfg.smooth_s * fps)), 1)
    inside = (t >= window[0]) & (t <= window[1])
    holds = []
    for side in ("left", "right"):
        raw = pd.DataFrame(_xy(wide, f"{side}_wrist"))
        xy = (raw.interpolate(limit=span, limit_area="inside")
                 .rolling(span, center=True, min_periods=1).median().to_numpy())
        speed = np.concatenate([[np.nan], np.linalg.norm(np.diff(xy, axis=0), axis=1)
                                / np.diff(t)]) / tl
        last = None
        for a, b in _runs(inside & (speed < cfg.still_speed)):
            if t[b - 1] - t[a] < cfg.still_s:
                continue
            spot = np.nanmedian(xy[a:b], axis=0)
            if np.isnan(spot).any():
                continue
            if last is None or np.linalg.norm(spot - last) / tl >= cfg.new_hold_tl:
                holds.append((float(t[a]), side, float(spot[0]), float(spot[1])))
                last = spot
    return sorted(holds)


def outline_colour(t: float, info: dict, sent: bool, cfg: RecapConfig) -> tuple:
    """Soft off-white while climbing; on a send, fades to green as the top is reached."""
    if not sent:
        return cfg.bone
    k = float(np.clip((t - (info["end"] - cfg.finish_s)) / cfg.fade_s, 0, 1))
    return tuple(int(b + (f - b) * k) for b, f in zip(cfg.bone, cfg.finish))


# ---------------------------------------------------------------- render

def render_recap(video: Path, out_path: Path, cfg: RecapConfig | None = None) -> Path:
    cfg = cfg or RecapConfig()
    video_id = video.stem
    info = climb_info(video_id)
    kp = load_keypoints(video_id)
    wide = to_wide(kp, cfg.min_conf)
    t_kp = wide["timestamp_ms"].to_numpy(float) / 1000
    if info["start"] is None or info["end"] is None:
        raise ValueError(f"{video_id}: no climb_start_s / climb_end_s in {LOG_PATH}")
    stats = climb_stats(wide, info["start"], info["end"], cfg)
    if info["outcome"] == "fell" and info["fall"]:
        stats["moves"] = info["fall"] - 1  # moves completed, so the card agrees with "fell on move N"

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t0 = max(info["start"] - cfg.lead_s, 0)
    t1 = info["end"] + cfg.tail_s
    W, H = cfg.width, cfg.height

    # camera path: follow the hips, smoothed
    hips = (_xy(wide, "left_hip") + _xy(wide, "right_hip")) / 2
    cam_x = smooth(hips[:, 0], t_kp, cfg.follow_s)
    cam_y = smooth(hips[:, 1], t_kp, cfg.follow_s)
    frame_of = dict(zip(wide["frame_idx"].astype(int), range(len(wide))))
    joints = {c[:-2] for c in wide.columns if c.endswith("_x")}

    lut, vig = grade_lut(), vignette(W, H)
    style = (info["style"] or "").replace("dihedral", "corner")
    colour, _, grade = (info["problem"] or "-").partition("-")
    sent = info["outcome"] == "send"
    head = text_layer([
        ("SENT" if sent else "FELL", 96, (110, 40), (255, 255, 255)),
        (f"{grade}", 96, (W - 330, 40), (255, 255, 255)),
        (f"{info['gym'] or ''}  ·  {style}  ·  {info['date'] or ''}".upper(), 38,
         (110, 170), (220, 220, 220)),
    ], W, 240)
    chip = HOLD_COLOURS.get(colour.lower(), (200, 200, 200))
    third = (f"FELL ON MOVE {info['fall']}" if not sent and info["fall"] is not None
             else f"{stats['straight']:.0%} ON STRAIGHT ARMS")
    stats_layer = text_layer([
        (f"{stats['time_s']:.0f}s", 150, (110, 0), (255, 255, 255)),
        ("ON THE WALL", 40, (110, 190), cfg.accent),
        (f"{stats['moves']}", 150, (620, 0), (255, 255, 255)),
        ("HAND MOVES", 40, (620, 190), cfg.accent),
        (third, 52, (110, 300), (255, 255, 255)),
    ], W, 400)
    brand = text_layer([("PROJECT BOULDER", 34, (0, 0), (235, 235, 235))], 380, 50)

    masker = pick_mask_source(cfg)
    plate = background_plate(cap, cfg.shrink) if masker is None else None
    soft_mask = None
    holds = hand_holds(wide, (info["start"], info["end"]))
    shoulders = (_xy(wide, "left_shoulder") + _xy(wide, "right_shoulder")) / 2
    chest = shoulders + cfg.trace_at * (hips - shoulders)  # on the line shoulders -> hips
    path_x = smooth(chest[:, 0], t_kp, cfg.path_smooth_s)
    path_y = smooth(chest[:, 1], t_kp, cfg.path_smooth_s)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_writer(out_path, fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    last = None
    while True:
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > t1:
            break
        fidx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
        sh, sw = frame.shape[:2]
        # crop a window around the camera point, then scale to 1080x1920
        i = frame_of.get(fidx)
        cx = cam_x[i] if i is not None and np.isfinite(cam_x[i]) else sw / 2
        cy = cam_y[i] if i is not None and np.isfinite(cam_y[i]) else sh / 2
        crop_h = sh / cfg.zoom
        crop_w = min(crop_h * W / H, sw)
        x0 = float(np.clip(cx - crop_w / 2, 0, sw - crop_w))
        y0 = float(np.clip(cy - crop_h * 0.45, 0, sh - crop_h))
        sx, sy = W / crop_w, H / crop_h
        M = np.float32([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]])
        img = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR)
        img = cv2.LUT(img, lut)
        img = cv2.multiply(img, vig, scale=1 / 255)

        # climber pops: background loses colour and light, the climber keeps both
        if i is not None and info["start"] - 0.3 <= t <= info["end"] + 0.2:
            if masker is not None:
                raw_mask = masker(frame, t)
                Mm = M
            else:
                small = cv2.resize(frame, None, fx=1 / cfg.shrink, fy=1 / cfg.shrink,
                                   interpolation=cv2.INTER_AREA)
                region = pose_region(wide, i, joints, small.shape[:2], cfg.shrink, 25)
                raw_mask = body_mask(small, plate, region, cfg).astype(np.float32)
                Mm = M.copy()
                Mm[:, :2] *= cfg.shrink  # small-mask pixels -> output pixels
            if raw_mask is not None:
                soft_mask = (raw_mask if soft_mask is None or soft_mask.shape != raw_mask.shape
                             else cfg.mask_smooth * soft_mask + (1 - cfg.mask_smooth) * raw_mask)
        else:
            soft_mask, Mm = None, None
        if soft_mask is not None and Mm is not None:
            alpha = cv2.warpAffine(soft_mask, Mm, (W, H), flags=cv2.INTER_LINEAR)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 3)
            grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            bg = cv2.addWeighted(img, cfg.bg_saturation, grey, 1 - cfg.bg_saturation, 0)
            bg = cv2.convertScaleAbs(bg, alpha=cfg.bg_brightness)
            a3 = cv2.merge([alpha.astype(np.uint8)] * 3)
            img = cv2.add(cv2.multiply(img, a3, scale=1 / 255),
                          cv2.multiply(bg, 255 - a3, scale=1 / 255))

        # route: the climber's line (smoothed chest path) drawn as it happens, plus a
        # ring where each hand lands and a small dot left on every hold used
        colour = outline_colour(t, info, sent, cfg)
        path_i = np.flatnonzero((t_kp >= info["start"]) & (t_kp <= min(t, info["end"]))
                                & np.isfinite(path_x))
        if len(path_i) > 1:
            pts = np.stack([(path_x[path_i] - x0) * sx, (path_y[path_i] - y0) * sy], 1)
            pts = pts.astype(np.int32).reshape(-1, 1, 2)
            glow = np.zeros((H // 4, W // 4, 3), np.uint8)
            cv2.polylines(glow, [pts // 4], False, colour, 3, cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), 3)
            img = cv2.addWeighted(img, 1.0, cv2.resize(glow, (W, H)), cfg.glow * 1.5, 0)
            cv2.polylines(img, [pts], False, colour, cfg.route_px, cv2.LINE_AA)
        for th, _, x, y in (h for h in holds if h[0] <= t):
            p = (int((x - x0) * sx), int((y - y0) * sy))
            cv2.circle(img, p, 6, colour, -1, cv2.LINE_AA)
            age = (t - th) / cfg.hold_ring_s
            if age < 1:
                ring = img.copy()
                cv2.circle(ring, p, int(18 + 60 * age), colour, 5, cv2.LINE_AA)
                img = cv2.addWeighted(ring, 1 - age, img, age, 0)

        # card on top
        panel(img, 0, 0, W, 250)
        cv2.rectangle(img, (40, 62), (84, 150), chip, -1)
        blend(img, head, 0, 0)
        blend(img, brand, W - 380, H - 80)
        writer.write(img)
        if t <= info["end"] or last is None:
            last = img  # freeze on the last frame still on the wall

    # freeze frame with stats, on the last moment on the wall
    if last is not None:
        still = last.copy()
        panel(still, 0, H - 620, W, H - 120, dark=0.7)
        blend(still, stats_layer, 0, H - 560)
        for _ in range(int(cfg.freeze_s * fps)):
            writer.write(still)
    writer.release()
    cap.release()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    for video in args.videos:
        out = render_recap(video, args.out / f"{video.stem}_recap.mp4")
        print(f"{video.name} -> {out}")


if __name__ == "__main__":
    main()
