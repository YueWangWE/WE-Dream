#!/usr/bin/env python3
"""Contact sheets pairing each segment's frames with its caption.

The pixel-offset check proves our mp4 frame j is the source's frame
start_frame + j. It says nothing about whether the *caption* bolted onto that
range describes what is happening in it -- the two come from different places
(the exporter's trim filter vs. the c3 table's vlm_description), and a
per-segment mix-up would leave every structural invariant intact.

No automated check can settle that; it needs eyes. So: one sheet per
multi-segment mcap, one row per segment, six evenly spaced frames per row with
the caption printed above them. Multi-segment files are the interesting case
because a shifted caption assignment only shows up when a file has more than one
caption to shift.

Frames are read from our exported mp4s, not the source, so what is on the sheet
is exactly what the dataloader will feed the model.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Contact sheets pairing each segment's frames with its caption.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--selection_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--min_segments", type=int, default=2,
                   help="Only sheet files with at least this many segments; a "
                        "single-segment file has no caption assignment to check.")
    p.add_argument("--segments_per_sheet", type=int, default=5,
                   help="Split into several sheets above this many segments. The "
                        "whole point is reading the caption against the frames, and "
                        "a 13-segment file in one image is 3000 px tall -- any viewer "
                        "scales it down until the text is unreadable.")
    return p.parse_args()


_args = parse_args()
OUT = Path(_args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)
SEL = json.load(open(_args.selection_json))

TH_W, TH_H = 300, 169
NCOL = 6
PAD = 8
TEXT_W = 150  # wrap width in characters

try:
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    FFMPEG = "ffmpeg"

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]


def load_font(size: int):
    for c in FONT_CANDIDATES:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


F_TXT = load_font(15)
F_SUB = load_font(13)
F_HDR = load_font(20)


def grab(path: str, idxs: list[int]) -> list[Image.Image]:
    idxs = sorted(set(idxs))
    expr = "+".join(f"eq(n\\,{i})" for i in idxs)
    cmd = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
        "-vf", f"select='{expr}',scale={TH_W}:{TH_H}",
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    fb = TH_W * TH_H * 3
    n = len(out) // fb
    a = np.frombuffer(out, dtype=np.uint8)[: n * fb].reshape(n, TH_H, TH_W, 3)
    return [Image.fromarray(a[k]) for k in range(n)]


made = []
for m in SEL:
    if m["nseg"] < _args.min_segments:
        continue
    segs = m["segments"]
    per = max(1, _args.segments_per_sheet)
    pages = [(k, segs[k:k + per]) for k in range(0, len(segs), per)]

    for pno, (base, page) in enumerate(pages, 1):
        # Measure first so the sheet is exactly as tall as the wrapped text needs.
        rows = []
        for off, s in enumerate(page):
            si = base + off
            head = (f"SEGMENT {si}   source frames "
                    f"[{s['start_frame']}, {s['end_frame']})   "
                    f"{s['num_frames']} frames = {s['num_frames'] / 30:.1f} s")
            lines = textwrap.wrap(s["task_text"], TEXT_W) or [""]
            rows.append((head, lines))

        line_h = 19
        row_hs = [PAD + 18 + len(ls) * line_h + PAD + TH_H + PAD for _, ls in rows]
        width = PAD + NCOL * (TH_W + PAD)
        hdr_h = 62
        canvas = Image.new("RGB", (width, hdr_h + sum(row_hs)), (250, 250, 252))
        d = ImageDraw.Draw(canvas)

        part = f"   [part {pno}/{len(pages)}]" if len(pages) > 1 else ""
        d.text((PAD, 8), f"{m['stem']}{part}", font=F_HDR, fill=(10, 10, 10))
        d.text((PAD, 34),
               f"{m['nseg']} segments   native_fps={m['native_fps']}   "
               f"6 evenly spaced frames per segment   "
               f"frames read from the exported mp4 = exactly what training sees",
               font=F_SUB, fill=(90, 90, 100))

        y = hdr_h
        for off, s in enumerate(page):
            si = base + off
            head, lines = rows[off]
            band = (238, 240, 248) if si % 2 == 0 else (250, 250, 252)
            d.rectangle([0, y, width, y + row_hs[off]], fill=band)
            d.text((PAD, y + PAD), head, font=F_SUB, fill=(120, 60, 160))
            ty = y + PAD + 18
            for ln in lines:
                d.text((PAD, ty), ln, font=F_TXT, fill=(15, 15, 20))
                ty += line_h

            n = s["num_frames"]
            idxs = [int(round(k * (n - 1) / (NCOL - 1))) for k in range(NCOL)]
            ims = grab(s["mp4_path"], idxs)
            iy = ty + PAD
            for k, im in enumerate(ims[:NCOL]):
                ix = PAD + k * (TH_W + PAD)
                canvas.paste(im, (ix, iy))
                lab = f"f{idxs[k]}"
                d.rectangle([ix, iy, ix + 58, iy + 16], fill=(0, 0, 0))
                d.text((ix + 4, iy + 1), lab, font=F_SUB, fill=(255, 255, 255))
            y += row_hs[off]

        suffix = f"_p{pno}" if len(pages) > 1 else ""
        p = OUT / f"{m['nseg']:02d}seg_{m['stem']}{suffix}.jpg"
        canvas.save(p, quality=88)
        made.append(p)
        print(f"  {p}   {canvas.size[0]}x{canvas.size[1]}", flush=True)

print(f"\n{len(made)} sheets")
