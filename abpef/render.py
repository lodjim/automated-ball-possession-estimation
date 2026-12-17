"""Draw track IDs and a running scoreboard below the image, preserving source PTS."""
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detection import frames
from .possession import LABELS, percentages

INK = (13, 23, 38)
MUTED = (159, 177, 195)
TEXT = (244, 247, 252)
GOLD = (255, 218, 98)
COLORS = {"A": (255, 99, 117), "B": (114, 211, 255), "unknown": MUTED,
          "excluded": (71, 87, 110), None: (206, 210, 218)}


@lru_cache(None)
def font(size, bold=False):
    from matplotlib import get_data_path
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def pct(value):
    return "—" if value is None else f"{value:.1f}%"


def footer(r, seconds, timeline, end):
    panel = Image.new("RGB", (1280, 124), INK)
    draw = ImageDraw.Draw(panel)
    stats = percentages(seconds)
    for x in [210, 435, 710, 995]:
        draw.line((x, 20, x, 76), fill=(53, 69, 89))
    def label(x, text, value, color=TEXT):
        draw.text((x, 16), text, fill=MUTED, font=font(14, True))
        draw.text((x, 37), value, fill=color, font=font(27, True))
    t = r["t"]
    label(28, "CLIP TIME", f"{int(t//60):02}:{t%60:04.1f}")
    for team, x in zip("AB", [239, 464]):
        label(x, f"TEAM {team}    /    {seconds[team]:.1f} s", pct(stats["possession_pct"][team]), COLORS[team])
    status = f"Team {r['team']}   #{r['owner']}" if r["owner"] else (
        "Out of play" if not r["eligible"] else "Unknown")
    label(740, "CURRENT CONTROL", status, COLORS[r["team"]] if r["owner"] else TEXT)
    label(1023, "COVERAGE", pct(stats["coverage_pct"]), GOLD)
    draw.text((1248, 52), f"{seconds['unknown']:.1f}s unclear", fill=MUTED, font=font(14), anchor="rm")
    x = round(1224*(r["t"]+r["duration"])/end)
    timeline[:, round(1224*r["t"]/end):x] = COLORS[r["team"]]
    panel.paste(Image.fromarray(timeline), (28, 96))
    draw.line((28+x, 91, 28+x, 109), fill=TEXT, width=3)
    return np.asarray(panel)[:, :, ::-1]


def annotate(frame, r, seconds, timeline, end):
    h, w = frame.shape[:2]
    scale = w/1280
    if r["eligible"]:
        used = []
        for p in sorted(r["actors"], key=lambda a: a["id"] != r["owner"]):
            if p["conf"] < .25:
                continue
            x1, y1, x2, y2 = map(round, p["box"])
            x = (x1+x2)//2
            active = p["id"] == r["owner"]
            color = (GOLD if active else COLORS[p["team"]])[::-1]
            rx = max(7, min(round(45*scale), round((x2-x1)*.48)))
            for c, thickness in [(INK[::-1], 5), (color, 3)]:
                cv2.ellipse(frame, (x, y2), (rx, max(3, rx//4)), 0, -35, 215,
                            c, max(1, round(thickness*scale)), cv2.LINE_AA)
            prefix = {"referee": "R", "goalkeeper": "GK"}.get(p["role"], p["team"] or "?")
            tag = f"{prefix} {p['id']}"
            fs = max(.32, .48*scale)
            tw, th = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0]
            left, top = max(0, min(w-tw-12, x-tw//2-6)), max(0, y1-th-20)
            while top > th+12 and any(abs(top-y) < th+12 and abs(left-u) < tw+14 for u, y in used):
                top -= th+12
            used.append((left, top))
            cv2.rectangle(frame, (left, top), (left+tw+12, top+th+10), INK[::-1], -1)
            cv2.rectangle(frame, (left, top), (left+3, top+th+10), color, -1)
            cv2.putText(frame, tag, (left+7, top+th+5), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        color, 1, cv2.LINE_AA)
        if r["ball"]:
            bx, by, _, origin = r["ball"]
            center = round(bx), round(by)
            radius = max(7, round(21*scale))
            for i in range(0, 360, 90):
                for color, thickness in [(INK, 5), (GOLD if origin == "observed" else TEXT, 3)]:
                    cv2.ellipse(frame, center, (radius, radius), 0, i+10, i+70, color[::-1],
                                max(1, round(thickness*scale)), cv2.LINE_AA)
    bar = footer(r, seconds, timeline, end)
    bar = cv2.resize(bar, (w, max(2, round(62*scale)*2)), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(np.vstack((frame, bar)), 0, h%2, 0, w%2, cv2.BORDER_CONSTANT)


def render(source, rows, destination):
    seconds = dict.fromkeys((*LABELS, "excluded"), 0.)
    timeline = np.full((8, 1224, 3), (45, 61, 81), np.uint8)
    end = rows[-1]["t"] + rows[-1]["duration"]
    rate = Fraction(1 / np.median([r["duration"] for r in rows])).limit_denominator(1001)
    base = Fraction(1, 90000)
    with av.open(str(destination), "w", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "19", "preset": "veryfast", "bf": "0"}
        stream.codec_context.time_base = base
        for i, (r, (t, _, frame)) in enumerate(zip(rows, frames(source), strict=True)):
            seconds[r["team"]] += r["duration"]
            image = annotate(frame, r, seconds, timeline, end)
            if i == 0:
                stream.height, stream.width = image.shape[:2]
            vf = av.VideoFrame.from_ndarray(image, format="bgr24")
            vf.pts, vf.time_base = round(t / base), base
            vf.duration = round(r["duration"]/base)
            output.mux(stream.encode(vf))
        output.mux(stream.encode())
