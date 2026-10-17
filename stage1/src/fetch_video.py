"""Download an internet demonstration video and normalise it to fixed fps/resolution."""
import argparse
import subprocess
from pathlib import Path


def download(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = str(out_dir / "%(id)s.%(ext)s")
    subprocess.run(
        ["yt-dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]",
         "--merge-output-format", "mp4", "-o", tmpl, url],
        check=True,
    )
    newest = max(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return newest


def normalise(src: Path, out_dir: Path, fps: int, height: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{src.stem}_{height}p{fps}.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src),
         "-vf", f"scale=-2:{height},fps={fps}",
         "-an", "-c:v", "libx264", "-crf", "18", str(dst)],
        check=True,
    )
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="youtube/any yt-dlp URL, or a local video path")
    ap.add_argument("--raw", default="../data/raw")
    ap.add_argument("--out", default="../data/clips")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    src = Path(a.source)
    if not src.exists():
        src = download(a.source, Path(a.raw))
    print("normalising", src)
    print("->", normalise(src, Path(a.out), a.fps, a.height))
