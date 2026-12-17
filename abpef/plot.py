"""Plot the per-frame methods against a time-aligned reference."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .possession import read_intervals


def plot(folder, reference):
    with (folder/"frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    intervals = read_intervals(reference, labeled=True)
    for r in rows:
        r["reference"] = next(tag for a, b, tag in intervals if a <= float(r["start"]) < b)
    colors = {"A": "#D83651", "B": "#087FAE", "unknown": "#C9D4DE", "excluded": "#435368"}
    fig, ax = plt.subplots(figsize=(11, 3.25))
    fig.subplots_adjust(left=.18, right=.96, top=.72, bottom=.21)
    fig.text(.033, .875, "Control across the clip", fontsize=16, weight="bold", color="#0D1726")
    for i, key in enumerate(["reference", "baseline", "team"]):
        for label, group in groupby(rows, key=lambda r: r[key]):
            segment = list(group)
            left = float(segment[0]["start"])
            width = sum(float(r["duration"]) for r in segment)
            ax.barh(2-i, width, height=.63, left=left, color=colors[label], linewidth=0)
    for r in rows:
        if r["cut"] == "1":
            ax.axvline(float(r["start"]), lw=1.4, ls="--", color="#182A40")
            ax.text(float(r["start"]), 2.55, "Camera cut", fontsize=9, ha="center")
    ax.set_xlim(0, float(rows[-1]["start"]) + float(rows[-1]["duration"]))
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([2, 1, 0], ["Reference", "Nearest player", "Proposed"], fontsize=11)
    ax.set_xlabel("Elapsed seconds", color="#435368")
    ax.tick_params(axis="both", length=0, pad=9, colors="#263C53")
    ax.spines[:].set_visible(False)
    handles = [Patch(color=c, label=("Team "+k if k in ("A", "B") else k.title())) for k, c in colors.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.974, .97),
               ncol=4, frameon=False, handlelength=1, columnspacing=1.2)
    fig.savefig(folder/"timeline.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.labels)
