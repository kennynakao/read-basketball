"""Portable font discovery, video encoding, and optional audio muxing."""
import os
from pathlib import Path
import shutil
import subprocess

import cv2
from PIL import ImageFont


def choose_font(env, names):
    requested = os.environ.get(env)
    if requested:
        ImageFont.truetype(requested, 12)
        return requested
    for filename in names:
        try:
            ImageFont.truetype(filename, 12)
        except OSError:
            continue
        return filename
    raise SystemExit(f"Install DejaVu Sans or set {env} to a matching font file.")


DIN = choose_font("READ_DISPLAY_FONT", [
    "DIN Condensed Bold.ttf", "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "DejaVuSansCondensed-Bold.ttf", "LiberationSansNarrow-Bold.ttf", "arialbd.ttf",
])
SANS = choose_font("READ_TEXT_FONT", [
    "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
    "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf",
])
BOLD = choose_font("READ_BOLD_FONT", [
    "Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf",
])


def ffmpeg_path(requested):
    if requested:
        return shutil.which(str(requested))
    return shutil.which("ffmpeg")


def video_writer(path, width, height, fps, ffmpeg=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg:
        class Pipe:
            def __init__(self):
                self.process = subprocess.Popen([
                    ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
                ], stdin=subprocess.PIPE)

            def write(self, frame):
                self.process.stdin.write(frame.tobytes())

            def release(self):
                self.process.stdin.close()
                if self.process.wait():
                    raise RuntimeError("FFmpeg H.264 encoding failed")

        return Pipe()
    os.environ.setdefault("OPENCV_FFMPEG_WRITER_OPTIONS", "preset;veryfast|crf;16")
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"avc1"), fps,
                             (width, height))
    if not writer.isOpened():
        raise SystemExit("Install FFmpeg with libx264 or provide an H.264-enabled OpenCV build.")
    return writer


def mux_score(ffmpeg, silent, score, output, seconds):
    if not ffmpeg:
        raise SystemExit("FFmpeg is needed to add the score. Use --silent for a video-only rebuild.")
    subprocess.run([
        ffmpeg, "-v", "error", "-y", "-i", str(silent), "-i", str(score),
        "-map", "0:v:0", "-map", "1:a:0", "-t", str(seconds),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ], check=True)
