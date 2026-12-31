"""
Stage 2 pictures: the body's rendered frames to a video, with a side panel
that draws the six legs' scored joint angles over time.

Why this exists. A metric can pass on a fly that lies on its back and
twitches one leg at 8 Hz. The video is the check that S1-S3 mean what they
say, and the panel next to it is the same record the metrics are computed
from, so an eye can compare the two without opening the npz.

MEASURED: nothing here is measured; the frames come from body.render()
and the angles from the trial's recording.
CHOSEN: the panel is half as wide as the frame (640 -> 320), one row per
leg in the order T1 left, T1 right, T2 left, T2 right, T3 left, T3 right,
a fixed y-range per row so the lines do not rescale from frame to frame,
and a cursor at the current time. MP4 through imageio + imageio-ffmpeg
(libx264, yuv420p, even dimensions), else an animated GIF through Pillow,
else a folder of PNG frames; `VideoWriter.format` says which one was used.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

LEG6 = ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right")
PANEL_FRACTION = 0.5          # CHOSEN: panel width relative to the body frame
DEFAULT_Y_RANGE = (-1.5, 1.5)  # rad; CHOSEN fallback when a joint has no range


def to_uint8(frame) -> np.ndarray:
    """(H, W, 3) uint8 from whatever body.render() returned (float 0-1, gray, RGBA)."""
    a = np.asarray(frame)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.shape[-1] == 4:
        a = a[..., :3]
    return np.ascontiguousarray(a)


def resize(frame: np.ndarray, size) -> np.ndarray:
    """Resize to (width, height) with Pillow; a no-op when the size already matches."""
    w, h = size
    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    from PIL import Image
    return np.asarray(Image.fromarray(frame).resize((w, h), Image.BILINEAR))


def _even(n: int) -> int:
    return n if n % 2 == 0 else n + 1


def compose(frame: np.ndarray, panel: np.ndarray | None) -> np.ndarray:
    """[frame | panel] side by side, padded to even width and height for yuv420p."""
    frame = to_uint8(frame)
    if panel is not None:
        panel = to_uint8(panel)
        if panel.shape[0] != frame.shape[0]:
            panel = resize(panel, (panel.shape[1], frame.shape[0]))
        frame = np.concatenate([frame, panel], axis=1)
    H, W = _even(frame.shape[0]), _even(frame.shape[1])
    if (H, W) != frame.shape[:2]:
        out = np.zeros((H, W, 3), dtype=np.uint8)
        out[: frame.shape[0], : frame.shape[1]] = frame
        frame = out
    return frame


class LegPanel:
    """
    Six rows of joint angle against time, one per leg, drawn up to the
    current time so the panel and the body frame advance together.

    seconds   : the trial length (the x axis is fixed to it)
    y_ranges  : {leg: (lo, hi)} rad, or one pair for every leg
    """

    def __init__(self, seconds: float, width: int = 320, height: int = 480,
                 leg_names=LEG6, y_ranges=DEFAULT_Y_RANGE, joint_label: str = "tibia"):
        self.seconds = float(seconds)
        self.width = int(width)
        self.height = int(height)
        self.legs = tuple(leg_names)
        if isinstance(y_ranges, dict):
            self.y_ranges = {leg: tuple(y_ranges.get(leg, DEFAULT_Y_RANGE)) for leg in self.legs}
        else:
            self.y_ranges = {leg: tuple(y_ranges) for leg in self.legs}
        self.joint_label = joint_label

    def draw(self, t_now: float, times, angles) -> np.ndarray:
        """
        times  : (n,) s, angles : (n, 6) rad in self.legs order, both up to now.
        Returns (height, width, 3) uint8.
        """
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (self.width, self.height), (18, 18, 22))
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        times = np.asarray(times, dtype=float)
        angles = np.asarray(angles, dtype=float)
        n_rows = len(self.legs)
        margin_l, margin_r, margin_t = 44, 6, 14
        row_h = (self.height - margin_t) / n_rows
        plot_w = self.width - margin_l - margin_r
        d.text((4, 1), f"{self.joint_label} angle (rad), {self.seconds:g} s", fill=(200, 200, 200), font=font)
        for i, leg in enumerate(self.legs):
            y0 = margin_t + i * row_h + 4
            y1 = margin_t + (i + 1) * row_h - 4
            lo, hi = self.y_ranges[leg]
            span = (hi - lo) if hi > lo else 1.0
            d.rectangle([margin_l, y0, margin_l + plot_w, y1], outline=(70, 70, 80))
            yz = y1 - (0.0 - lo) / span * (y1 - y0)
            if y0 <= yz <= y1:
                d.line([(margin_l, yz), (margin_l + plot_w, yz)], fill=(55, 55, 65))
            d.text((3, (y0 + y1) / 2 - 5), leg, fill=(220, 220, 220), font=font)
            if len(times) and angles.ndim == 2 and angles.shape[1] > i:
                a = angles[:, i]
                ok = np.isfinite(a)
                if ok.any():
                    xs = margin_l + np.clip(times[ok] / self.seconds, 0, 1) * plot_w
                    ys = y1 - np.clip((a[ok] - lo) / span, 0, 1) * (y1 - y0)
                    pts = list(zip(xs.tolist(), ys.tolist()))
                    if len(pts) >= 2:
                        d.line(pts, fill=(255, 105, 180) if i % 2 == 0 else (120, 200, 255), width=1)
                    elif pts:
                        d.point(pts[0], fill=(255, 105, 180))
                    d.text((margin_l + 2, y0 + 1), f"{a[ok][-1]:+.2f}", fill=(160, 160, 170), font=font)
            xc = margin_l + np.clip(t_now / self.seconds, 0, 1) * plot_w
            d.line([(xc, y0), (xc, y1)], fill=(255, 255, 255))
        return np.asarray(img).copy()


class VideoWriter:
    """
    Frames in, one file out. MP4 if imageio + imageio-ffmpeg are present and
    the encoder opens, else GIF through Pillow, else PNG frames in a folder.
    `path` may carry any suffix; the one actually written is `self.written`.
    """

    def __init__(self, path, fps: float = 50.0, size=None):
        self.path = Path(path)
        self.fps = float(fps)
        self.size = tuple(size) if size is not None else None   # (width, height) of the body frame
        self.format = None
        self.written = None
        self._w = None
        self._frames = []
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _open_mp4(self, shape):
        import imageio.v2 as iio
        import imageio_ffmpeg  # noqa: F401  (the plugin the mp4 writer needs)
        p = self.path.with_suffix(".mp4")
        p.parent.mkdir(parents=True, exist_ok=True)
        self._w = iio.get_writer(str(p), fps=self.fps, codec="libx264", pixelformat="yuv420p",
                                 macro_block_size=1, ffmpeg_log_level="error")
        self.format = "mp4"
        self.written = p

    def add(self, frame, panel=None):
        """Append one body frame (any size; resized to `size` if given) and its panel image."""
        frame = to_uint8(frame)
        if self.size is not None:
            frame = resize(frame, self.size)
        img = compose(frame, panel)
        if self.format is None:
            try:
                self._open_mp4(img.shape)
            except Exception as e:  # no imageio, no ffmpeg binary, or an encoder refusal: fall back
                self.format = "gif"
                self.fallback_reason = f"{type(e).__name__}: {e}"
        if self.format == "mp4":
            self._w.append_data(img)
        else:
            self._frames.append(img)
        self.n += 1

    def close(self) -> Path | None:
        if self.format == "mp4" and self._w is not None:
            self._w.close()
            self._w = None
        elif self.format == "gif":
            p = self.path.with_suffix(".gif")
            p.parent.mkdir(parents=True, exist_ok=True)
            try:
                from PIL import Image
                ims = [Image.fromarray(f) for f in self._frames]
                if ims:
                    ims[0].save(p, save_all=True, append_images=ims[1:], loop=0,
                                duration=int(round(1000.0 / self.fps)), optimize=False)
                    self.written = p
            except Exception as e:  # last resort: a folder of PNGs
                self.format = "png"
                self.fallback_reason = f"{type(e).__name__}: {e}"
                folder = self.path.with_suffix("")
                folder.mkdir(parents=True, exist_ok=True)
                from PIL import Image
                for i, f in enumerate(self._frames):
                    Image.fromarray(f).save(folder / f"frame_{i:05d}.png")
                self.written = folder
            self._frames = []
        return self.written


def write_video(frames, path, fps: float = 50.0, panels=None, size=None) -> OrderedDict:
    """
    A list of frames (and optional panel images) to one file. Returns
    {"path", "format", "n_frames", "fps"}; `format` is mp4, gif or png.
    """
    panels = list(panels) if panels is not None else [None] * len(frames)
    with VideoWriter(path, fps=fps, size=size) as w:
        for f, p in zip(frames, panels):
            w.add(f, p)
    return OrderedDict(path=str(w.written), format=w.format, n_frames=w.n, fps=fps,
                       fallback_reason=getattr(w, "fallback_reason", None))


def mp4_available() -> bool:
    """True when imageio and the imageio-ffmpeg binary can be imported (the MP4 path)."""
    try:
        import imageio.v2  # noqa: F401
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_exe()
        return True
    except Exception:
        return False
