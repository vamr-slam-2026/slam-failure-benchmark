"""Clips and contact sheet of the failure episodes of one ORB-SLAM3 sequence (after extract_episodes).

Each clip shows the raw image converted to grey (BGR2GRAY weights, exactly the image ORB-SLAM3 extracts on: since
preparation version 3 it gets the raw distorted images, no resize in orbslam3.yaml) of the representative run at the
native frame rate:
  top right     filled dot, green = valid online pose (state OK and pose_valid), red = no pose
  below it      the ORB-SLAM3 tracking state of the frame
  bottom right  't = 66.420 s · f 1328' (time since the first frame of the sequence, frame index)
  keypoints     if the run has out/keypoints.bin (mono_tum --dump_keypoints, eval/episodes/keypoints.py), ORB-SLAM3's
                keypoints of each frame (mvKeys: distorted image coordinates, status after the motion-only BA of
                the frame): map-point inliers green squares, outliers grey squares, temporary points blue,
                initialisation matches cyan. Unmatched keypoints are not drawn (about 1 500 per frame: they hide
                the image), so a frame without squares has no match at all
No outcome, legend or timeline. H.264 MP4 (libx264, CRF 20, preset veryfast, yuv420p).

ffmpeg: $FFMPEG, else `ffmpeg` on PATH, else the binary bundled with the imageio-ffmpeg package. Without any
of them OpenCV's VideoWriter (mp4v, not H.264) is used and a warning is printed.

CLI:
  python -m eval.episodes.render_videos --results-root R --prepared-root P --dataset D --sequence S
         [--out-root O] [--allow-version-mismatch] [--only ep01,ep03] [--keypoints auto|off]
Reads O/orbslam3/<D>/<S>/episodes/{episodes.csv, clips.json} (runs extract_episodes first if missing) and
writes <S>_ep<id>.mp4, <S>_contact.png and clips_rendered.csv there.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from eval.episodes import extract_episodes as X
from eval.episodes import keypoints as KP

GREEN = (34, 197, 94)
RED = (239, 68, 68)
KP_COLOURS = {KP.INLIER: (0, 230, 0), KP.OUTLIER: (160, 160, 160), KP.TEMPORARY: (40, 120, 255),
              KP.INIT_MATCH: (0, 220, 220)}
CRF, PRESET = 20, "veryfast"
N_THUMBS = 8
THUMB_W = 200


# --------------------------------------------------------------------------- ffmpeg
def find_ffmpeg() -> str | None:
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class Writer:
    """H.264 via an ffmpeg pipe, or OpenCV mp4v as the fallback."""

    def __init__(self, path: Path, w: int, h: int, fps: float, comment: str = ""):
        self.path, self.ffmpeg = path, find_ffmpeg()
        if self.ffmpeg:
            cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                   "-r", f"{fps:g}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                   "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   "-metadata", f"comment={comment}", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.encoder = f"libx264 crf {CRF} {PRESET} ({self.ffmpeg})"
        else:
            import cv2
            print("[render_videos] WARNING: no ffmpeg found; OpenCV VideoWriter (mp4v, not H.264)", file=sys.stderr)
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.encoder = "opencv mp4v (fallback, no ffmpeg)"

    def write(self, rgb: np.ndarray):
        if self.ffmpeg:
            self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        else:
            self.cv.write(rgb[:, :, ::-1].copy())

    def close(self):
        if self.ffmpeg:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {self.path}")
        else:
            self.cv.release()


# --------------------------------------------------------------------------- overlay
def _font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib
    name = "DejaVuSansMono-Bold.ttf" if mono else "DejaVuSans-Bold.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)


class Overlay:
    def __init__(self, w: int, h: int):
        s = h / 480.0
        self.w, self.h = w, h
        self.m = round(14 * s)                       # margin
        self.r = round(11 * s)                       # dot radius
        self.stroke = max(1, round(2 * s))
        self.f_state = _font(round(15 * s))
        self.f_time = _font(round(16 * s), mono=True)

    def text(self, d: ImageDraw.ImageDraw, xy, txt, font, anchor):
        d.text(xy, txt, font=font, fill=(255, 255, 255), anchor=anchor, stroke_width=self.stroke,
               stroke_fill=(0, 0, 0))

    def dot(self, d: ImageDraw.ImageDraw, cx, cy, r, valid: bool, outline: int):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=GREEN if valid else RED, outline=(0, 0, 0), width=outline)

    def keypoints(self, img: Image.Image, k: "KP.FrameKeypoints | None") -> Image.Image:
        """Matched keypoints as squares (ORB-SLAM3 viewer style); unmatched ones are not drawn."""
        if k is None or not len(k.x):
            return img
        d = ImageDraw.Draw(img)
        r = max(2, round(self.h / 480 * 3))
        for st in (KP.TEMPORARY, KP.INIT_MATCH, KP.OUTLIER, KP.INLIER):   # inliers on top
            m = k.status == st
            for x, y in zip(k.x[m], k.y[m]):
                d.rectangle([x - r, y - r, x + r, y + r], outline=KP_COLOURS[st], width=1)
                d.point([(x, y)], fill=KP_COLOURS[st])
        return img

    def draw(self, img: Image.Image, valid: bool, state: str, t: float, frame: int) -> Image.Image:
        d = ImageDraw.Draw(img)
        cx, cy = self.w - self.m - self.r, self.m + self.r
        self.dot(d, cx, cy, self.r, valid, self.stroke)
        self.text(d, (self.w - self.m, cy + self.r + round(self.m * 0.5)), state, self.f_state, "ra")
        self.text(d, (self.w - self.m, self.h - self.m), f"t = {t:.3f} s · f {frame}", self.f_time, "rs")
        return img


def load_rgb(path: Path) -> Image.Image:
    """The raw image converted to grey as ORB-SLAM3 does (cv::COLOR_BGR2GRAY: 0.299 R + 0.587 G + 0.114 B, the
    same weights as PIL's 'L'), as RGB so that the overlay can be coloured. Keypoints are in this image's pixels
    (mono_tum writes them divided by Camera.imageScale; orbslam3.yaml sets neither imageScale nor newWidth)."""
    return Image.open(path).convert("L").convert("RGB")


# --------------------------------------------------------------------------- sequence
def native_fps(ts: np.ndarray) -> float:
    """Camera rate: 1 / mean of the regular frame intervals (< 1.5 x median; dropped frames, e.g. the 1.3 s
    hole in TUM fr1_floor, and timestamp jitter would bias the plain mean / median). The clip plays at this
    constant rate; the overlay time shows any hole."""
    d = np.diff(ts)
    reg = d[d < 1.5 * np.median(d)]
    return round(1.0 / float(reg.mean()), 3)


def check_prepared(prepared: Path, frames: pd.DataFrame, allow_mismatch: bool, run_version: int) -> None:
    """Same frame list as the run; prepared version = run version = current version (unless allowed)."""
    from eval.run_format import read_frame_list
    fl = read_frame_list(prepared)
    if [f for _, f in fl] != list(frames["image_file"]) or [t for t, _ in fl] != list(frames["timestamp_text"]):
        raise ValueError(f"{prepared}/rgb.txt does not match the run's frame list")
    import yaml
    meta = prepared / "meta.yaml"
    pv = (yaml.safe_load(meta.read_text()) or {}).get("undistortion_version", 1) if meta.exists() else 1
    cur = X.current_version()
    if not (pv == cur == run_version):
        msg = f"version mismatch: prepared images {pv}, run {run_version}, current {cur}"
        if not allow_mismatch:
            raise ValueError(msg + " (--allow-version-mismatch for local tests only)")
        print(f"[render_videos] WARNING: {msg}: images and run do not match exactly (rendering test only)",
              file=sys.stderr)


def render_sequence(results_root: Path, prepared_root: Path, dataset: str, sequence: str, out_root: Path,
                    allow_mismatch: bool = False, only: set[str] | None = None,
                    keypoints: str = "auto") -> pd.DataFrame:
    out_dir = X.seq_out_dir(out_root, dataset, sequence)
    if not (out_dir / "episodes.csv").exists() or not (out_dir / "clips.json").exists():
        X.write_sequence(X.extract_sequence(results_root, dataset, sequence, allow_mismatch), out_dir)
    E = pd.read_csv(out_dir / "episodes.csv", keep_default_na=False)
    clips = json.loads((out_dir / "clips.json").read_text())
    warning = clips.get("warning", "")
    if warning and not allow_mismatch:
        raise ValueError(f"{out_dir}: tables were made with --allow-version-mismatch; rerun extract_episodes")
    if warning:
        print(f"[render_videos] {warning}", file=sys.stderr)
    prepared = Path(prepared_root) / dataset / sequence
    seq_dir = Path(results_root) / X.SYSTEM / dataset / sequence
    rows, sheet = [], []
    cache: dict[int, tuple] = {}
    for c in clips["clips"]:
        ep, run = c["episode"], int(c["run"])
        if only and ep not in only:
            continue
        if run not in cache:
            run_dir = seq_dir / f"run_{run}"
            f, _ = X.load_run_frames(run_dir)
            from eval.runs.io import undistortion_version
            check_prepared(prepared, f, allow_mismatch, undistortion_version(run_dir))
            ts = f["timestamp"].to_numpy(float)
            fps = native_fps(ts)
            kps = KP.load_for_run(run_dir) if keypoints == "auto" else None
            cache[run] = (f, ts - ts[0], X.valid_pose(f), fps, kps)
        f, t, valid, fps, kps = cache[run]
        idx = range(int(c["first"]), int(c["last"]) + 1)
        img0 = load_rgb(prepared / f["image_file"].iloc[idx[0]])
        w, h = img0.size
        ov = Overlay(w, h)
        path = out_dir / f"{sequence}_{ep}.mp4"
        comment = f"{dataset}/{sequence} {ep} run {run} frames {idx[0]}-{idx[-1]}" + (f" | {warning}" if warning else "")
        wr = Writer(path, w, h, fps, comment)
        thumbs_at = set(np.linspace(idx[0], idx[-1], N_THUMBS).round().astype(int).tolist())
        thumbs = []
        for i in idx:
            img = load_rgb(prepared / f["image_file"].iloc[i])
            raw = img.copy() if i in thumbs_at else None
            if kps is not None:
                ov.keypoints(img, kps.get(int(f["frame_idx"].iloc[i])))
            ov.draw(img, bool(valid[i]), str(f["state"].iloc[i]) or "-", float(t[i]), int(f["frame_idx"].iloc[i]))
            wr.write(np.asarray(img))
            if raw is not None:
                thumbs.append((raw, bool(valid[i]), float(t[i])))
        wr.close()
        r = E.loc[E["episode"] == ep].iloc[0]
        rows.append({"episode": ep, "run": run, "video": str(path), "first_frame": idx[0], "last_frame": idx[-1],
                     "n_frames": len(idx), "fps": fps, "duration_s": round(len(idx) / fps, 3),
                     "t_first_s": round(float(t[idx[0]]), 3), "t_last_s": round(float(t[idx[-1]]), 3),
                     "size_MB": round(path.stat().st_size / 1e6, 3), "encoder": wr.encoder,
                     "truncated": r["truncated"], "keypoints": "yes" if kps is not None else "no",
                     "warning": warning})
        sheet.append(([f"{ep}  {r['occurrence']}  {float(r['duration_s']):.1f} s", f"representative: run {run}"],
                      thumbs))
        print(f"[render_videos] {path.name}: {len(idx)} frames @ {fps:g} fps, {rows[-1]['size_MB']} MB")
    R = pd.DataFrame(rows)
    if len(R):
        R.to_csv(out_dir / "clips_rendered.csv", index=False)
    if sheet:
        contact_sheet(sheet, out_dir / f"{sequence}_contact.png", f"ORB-SLAM3 · {dataset}/{sequence}", warning)
    else:
        print(f"[render_videos] {dataset}/{sequence}: no episodes, no clips")
    return R


def contact_sheet(rows, path: Path, title: str, warning: str = "") -> None:
    """One row per episode: label (ID, occurrence, duration; representative run below), then N_THUMBS frames
    evenly over the clip of the representative run, each with its pose dot."""
    th_h = None
    label_w, pad, cap = 230, 8, 18
    f_lab, f_sub, f_cap, f_title = _font(16), _font(13), _font(12, mono=True), _font(18)
    imgs = []
    for _, thumbs in rows:
        r = []
        for im, valid, t in thumbs:
            tw = THUMB_W
            th = round(im.height * tw / im.width)
            th_h = th
            im = im.resize((tw, th), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            rr = 7
            d.ellipse([tw - 6 - 2 * rr, 6, tw - 6, 6 + 2 * rr], fill=GREEN if valid else RED, outline=(0, 0, 0), width=1)
            r.append((im, t))
        imgs.append(r)
    head = 34 + (22 if warning else 0)
    W = label_w + N_THUMBS * (THUMB_W + pad) + pad
    H = head + len(rows) * (th_h + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, font=f_title, fill=(20, 20, 20))
    if warning:
        d.text((pad, 32), warning, font=f_cap, fill=(200, 0, 0))
    y = head
    for ((label, sub), _), r in zip(rows, imgs):           # two lines: 'epXX  x/N runs  d s', representative run
        d.text((pad, y + th_h // 2 - 2), label, font=f_lab, fill=(20, 20, 20), anchor="ls")
        d.text((pad, y + th_h // 2 + 6), sub, font=f_sub, fill=(90, 90, 90), anchor="lt")
        x = label_w
        for im, t in r:
            sheet.paste(im, (x, y))
            d.text((x + THUMB_W // 2, y + th_h + 2), f"{t:.2f} s", font=f_cap, fill=(60, 60, 60), anchor="ma")
            x += THUMB_W + pad
        y += th_h + cap + pad
    sheet.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--prepared-root", type=Path, required=True, help="folder with <dataset>/<sequence>/rgb.txt")
    ap.add_argument("--out-root", type=Path, default=None, help="default: --results-root")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--allow-version-mismatch", action="store_true", help="local tests only")
    ap.add_argument("--only", default="", help="comma-separated episode ids")
    ap.add_argument("--keypoints", choices=["auto", "off"], default="auto",
                    help="auto: draw ORB-SLAM3's keypoints if the run has out/keypoints.bin")
    a = ap.parse_args(argv)
    only = set(x for x in a.only.split(",") if x) or None
    render_sequence(a.results_root, a.prepared_root, a.dataset, a.sequence, a.out_root or a.results_root,
                    a.allow_version_mismatch, only, a.keypoints)


if __name__ == "__main__":
    main()
