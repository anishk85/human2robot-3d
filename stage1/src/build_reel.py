"""
Assemble the conference video from the pieces rendered across the pipeline.

Everything is normalised to 1920x1080 at 30 fps on the same dark background
before concatenation: the sources range from 1280x592 at 12 fps to 1920x1120 at
10 fps, and concatenating those directly produces a file that stutters and
resizes mid-play.

Every number on the cards is one this pipeline actually measured. Nothing here
is rounded up for effect, and the limitations card is part of the edit rather
than an appendix, because the failures found along the way are the most
informative results we have.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/anish/cross-embodiment-gap")
OUT = ROOT / "runs/final"
TMP = OUT / "_parts"
W, H, FPS = 1920, 1080, 30
BG = (12, 11, 10)
FG = (236, 236, 236)
DIM = (150, 150, 150)
ACCENT = (112, 232, 159)
F = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, org, sc, col, w=1):
    cv2.putText(img, s, org, F, sc, col, w, cv2.LINE_AA)


def card(lines, seconds, name, rule_after=None):
    """A title/stat card. `lines` is (text, scale, colour, dy) tuples."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    y = 0
    for s, sc, col, dy in lines:
        y += dy
        if s == "---":
            cv2.line(img, (160, y - 12), (W - 160, y - 12), (58, 56, 52), 1)
            continue
        text(img, s, (160, y), sc, col, 2 if sc >= 1.0 else 1)
    p = TMP / f"{name}.png"
    cv2.imwrite(str(p), img)
    out = TMP / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-i", str(p),
                    "-t", str(seconds), "-r", str(FPS), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-vf", f"scale={W}:{H}", str(out)], check=True)
    return out


def clip(src, start, dur, name, label=None):
    """Cut, normalise to the reel's format, and letterbox onto the background."""
    out = TMP / f"{name}.mp4"
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
          f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:0x0C0B0A,fps={FPS}")
    if label:
        safe = label.replace(":", "\\:").replace("'", "")
        vf += (f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
               f"text='{safe}':x=52:y=h-62:fontsize=30:fontcolor=white:"
               f"box=1:boxcolor=0x0C0B0A@0.72:boxborderw=14")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(dur),
                    "-i", str(src), "-vf", vf, "-r", str(FPS), "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
                   check=True)
    return out


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    D = ROOT / "runs/demo"
    parts = []

    # Cards are short on purpose. This is a demonstration reel; the footage is
    # the argument and text slides are only signposts between sections.
    parts.append(card([
        ("Manipulation data from ordinary video", 1.18, FG, 330),
        ("---", 0, FG, 62),
        ("two hands, one camera  ->  metric 3D hand motion", 0.72, DIM, 54),
        ("Anish Kumar   -   IIT Mandi", 0.66, ACCENT, 72),
    ], 5, "00_title"))

    parts.append(card([
        ("14 bimanual demonstrations, 4K30, one camera.", 0.95, FG, 410),
        ("No depth sensor. No mocap. No teleoperation. No gloves.", 0.92, ACCENT, 62),
    ], 4, "01_input"))

    # --- the recorded demonstrations, annotated -------------------------------
    for i, (clip_name, lab, ss, dur) in enumerate([
            ("VID20261012215316_overlay.mp4", "fold towel  -  two hands", 1, 7),
            ("VID20261012215354_overlay.mp4", "unfold and align", 1, 6),
            ("shelf_reach_take01_overlay.mp4", "reach to shelf", 1, 6),
            ("VID20261012215955_overlay.mp4", "close laptop", 1, 6),
            ("VID20261012215552_overlay.mp4", "place lid", 1, 5),
            ("pickplace_cardbox_take01_overlay.mp4", "pick and place  -  cardbox", 2, 6),
            ("VID20261012215818_overlay.mp4", "take from shelf", 1, 6),
            ("pickplace_can_take01_overlay.mp4", "pick and place  -  can", 2, 6),
    ]):
        f = D / clip_name
        if f.exists():
            parts.append(clip(f, ss, dur, f"03_{i:02d}", lab))

    parts.append(card([
        ("Both hands, in metres", 1.1, ACCENT, 430),
        ("rays join each fingertip in 3D to its projection on the frame", 0.72, DIM, 58),
    ], 4, "04_step1"))

    for i, (nm, ss, dur) in enumerate([("proof_cardbox.mp4", 2, 12),
                                       ("proof_flask.mp4", 3, 10),
                                       ("proof_can.mp4", 2, 9)]):
        f = D / nm
        if f.exists():
            parts.append(clip(f, ss, dur, f"05_{i:02d}"))

    parts.append(card([
        ("reprojection vs detected 2D keypoints", 0.72, DIM, 400),
        ("17 px mean   on 1920 x 1080", 1.05, FG, 62),
        ("recovered depth 81-87 cm      tag measurement 79 cm", 0.72, ACCENT, 62),
    ], 5, "06_metric"))

    parts.append(card([
        ("Observation and reconstruction, same instant", 0.95, ACCENT, 440),
    ], 3, "07_step2"))

    for i, (nm, ss, dur) in enumerate([
            ("panels_VID20261012215316.mp4", 2, 11),
            ("panels_VID20261012215955.mp4", 2, 9),
            ("panels_pickplace_cardbox_take01.mp4", 2, 9),
            ("panels_pickplace_flask_take01.mp4", 2, 8)]):
        f = D / nm
        if f.exists():
            parts.append(clip(f, ss, dur, f"08_{i:02d}"))

    f = D / "VID20261012215316_hands3d.mp4"
    if f.exists():
        parts.append(clip(f, 2, 8, "09_hands3d", "both hands, crop-corrected MANO"))

    # The rest of the recorded set. Breadth is the point here: the same pipeline
    # runs unchanged across objects, grasps and viewpoints.
    parts.append(card([
        ("The same pipeline, across the set", 1.0, ACCENT, 440),
    ], 3, "10_more"))

    for i, (clip_name, lab, ss, dur) in enumerate([
            ("VID20261012215420_overlay.mp4", "lift and place", 1, 6),
            ("VID20261012215613_overlay.mp4", "two-handed transfer", 1, 5),
            ("pickplace_flask_take01_overlay.mp4", "pick and place  -  flask", 2, 6),
            ("VID20261012215723_overlay.mp4", "reach and grasp", 1, 6),
            ("pickplace_whitebox_take01_overlay.mp4", "pick and place  -  white box", 2, 6),
            ("VID20261012215801_overlay.mp4", "place on shelf", 1, 6),
    ]):
        f = D / clip_name
        if f.exists():
            parts.append(clip(f, ss, dur, f"11_{i:02d}", lab))

    parts.append(card([
        ("What does not work yet", 1.0, (120, 160, 245), 360),
        ("---", 0, FG, 44),
        ("A 40 mm tag on a 73 mm bottle is not planar: the object track", 0.70, FG, 56),
        ("survives in only 17% of frames.", 0.70, FG, 42),
        ("14 demonstrations is too few to claim generalisation.", 0.70, FG, 50),
        ("Scaling the recording is the point of making it this cheap.", 0.70, DIM, 42),
    ], 7, "14_limits"))

    parts.append(card([
        ("Both hands. One camera. No depth sensor.", 0.92, FG, 450),
        ("Anish Kumar   -   IIT Mandi", 0.68, ACCENT, 62),
    ], 4, "15_end"))

    lst = TMP / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    final = OUT / "cross_embodiment_reel.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "19", "-r", str(FPS), str(final)], check=True)
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(final)], capture_output=True, text=True)
    sec = float(d.stdout.strip())
    text_s = 5 + 4 + 4 + 5 + 3 + 7 + 4
    print(f"wrote {final}  {int(sec//60)}:{sec%60:04.1f}  from {len(parts)} segments")
    print(f"  text cards {text_s}s of {sec:.0f}s ({100*text_s/sec:.0f}%), footage {100-100*text_s/sec:.0f}%")


if __name__ == "__main__":
    main()
