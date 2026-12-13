"""走行の学習のグラフ（スマホ用）：「指令についていけた度」と「立てた時間」を run ごとに色分け
  python tools/drive_curve.py out.png runs/full_drive4 runs/full_drive5
"""
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

out, runs = sys.argv[1], sys.argv[2:]
COL = [(150, 150, 150), (20, 110, 200), (220, 90, 30), (40, 160, 70)]
W, H, P = 900, 620, 60
img = Image.new("RGB", (W, H), "white")
dr = ImageDraw.Draw(img)
data = []
for r in runs:
    rows = [x for x in csv.DictReader(open(os.path.join(r, "progress.csv"), encoding="utf-8")) if x.get("rollout/ep_len_mean")]
    xs = np.array([float(x["time/total_timesteps"]) for x in rows])
    tr = np.array([float(x.get("train/track") or "nan") for x in rows])
    ln = np.array([float(x["rollout/ep_len_mean"]) / 100 for x in rows])
    data.append((os.path.basename(r), xs, tr, ln))
x0 = min(d[1][0] for d in data)
x1 = max(d[1][-1] for d in data)
panels = [("follow commands (track, 0-1)", 2, 0.4, 0.7, 40), ("average standing time (s, max 20)", 3, 0, 20, 340)]
for title, k, lo, hi, top in panels:
    bot = top + 230
    dr.rectangle([P, top, W - 20, bot], outline=(180, 180, 180))
    dr.text((P, top - 18), title, fill=(0, 0, 0))
    for frac in (0.25, 0.5, 0.75):
        y = bot - (bot - top) * frac
        dr.line([P, y, W - 20, y], fill=(235, 235, 235))
        dr.text((8, y - 6), f"{lo + (hi - lo) * frac:.2f}" if hi < 2 else f"{lo + (hi - lo) * frac:.0f}", fill=(90, 90, 90))
    for i, d in enumerate(data):
        xs, ys = d[1], d[k]
        m = ~np.isnan(ys)
        if m.sum() < 2:
            continue
        xs, ys = xs[m], ys[m]
        if len(ys) > 20:                       # 9 点でならす（端は切る：端が落ちて見えないように）
            ys = np.convolve(ys, np.ones(9) / 9, mode="valid")
            xs = xs[4:-4]
        px = P + (W - 20 - P) * (xs - x0) / max(x1 - x0, 1)
        py = bot - (bot - top) * np.clip((ys - lo) / (hi - lo), 0, 1)
        dr.line(list(zip(px, py)), fill=COL[i % 4], width=3)
for i, d in enumerate(data):
    dr.text((P + 10 + 220 * i, H - 40), f"-- {d[0]}  last track {np.nanmean(d[2][-20:]):.3f}", fill=COL[i % 4])
dr.text((P, H - 22), f"steps {x0/1e6:.1f}M -> {x1/1e6:.1f}M", fill=(90, 90, 90))
img.save(out)
print("グラフ：", out)
