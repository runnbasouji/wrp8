"""スマホでも見られる「学習のようす」レポートを作る
  python tools/report.py runs/full_balance5 report
出力：report_curve.png（学習のグラフ）、report_video.mp4（いちばん新しい AI が、
     止まる→前→止まる→左に曲がる を「ずらし方式」でやる 12 秒の動画。ランダム化あり）
"""
import csv
import glob
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

run_dir, out = sys.argv[1], sys.argv[2]

# ---- グラフ（立てた時間の平均、20 秒が満点）
rows = list(csv.DictReader(open(os.path.join(run_dir, "progress.csv"), encoding="utf-8")))
xs = np.array([float(r["time/total_timesteps"]) for r in rows if r.get("rollout/ep_len_mean")])
ys = np.array([float(r["rollout/ep_len_mean"]) / 100 for r in rows if r.get("rollout/ep_len_mean")])
W, H, P = 900, 420, 60
img = Image.new("RGB", (W, H), "white")
dr = ImageDraw.Draw(img)
dr.rectangle([P, 30, W - 20, H - P], outline=(180, 180, 180))
for s in (5, 10, 15, 20):
    y = H - P - (H - P - 30) * s / 20
    dr.line([P, y, W - 20, y], fill=(230, 230, 230))
    dr.text((10, y - 6), f"{s}s", fill=(90, 90, 90))
if len(xs) > 1:
    px = P + (W - 20 - P) * (xs - xs[0]) / max(xs[-1] - xs[0], 1)
    py = H - P - (H - P - 30) * np.clip(ys, 0, 20) / 20
    dr.line(list(zip(px, py)), fill=(20, 110, 200), width=3)
dr.text((P, 8), f"{os.path.basename(run_dir)}: average standing time (max 20 s)   latest {ys[-1]:.1f} s", fill=(0, 0, 0))
dr.text((P, H - P + 10), f"steps {xs[0]/1e6:.2f}M -> {xs[-1]/1e6:.2f}M", fill=(90, 90, 90))
img.save(out + "_curve.png")

# ---- 動画（いちばん新しい保存）
ck = sorted(glob.glob(os.path.join(run_dir, "ckpt_*_steps.zip")), key=lambda f: int(re.search(r"(\d+)_steps", f).group(1)))
if ck:
    import bias_drive as B
    from wrp8_env import WRP8Env
    import imageio
    path = ck[-1][:-4]
    drv = B.BiasDriver(path)
    env = WRP8Env(task="balance", randomize=True, pushes=False)
    obs, _ = env.reset(seed=int(xs[-1]) % 1000)
    frames = []
    plan = [(0.0, 0.0, 3), (0.15, 0.0, 4), (0.0, 0.0, 2), (0.0, 0.8, 3)]
    fell = False
    for v, w, sec in plan:
        for i in range(int(sec * 100)):
            obs, r, term, trunc, info = env.step(drv.act(obs, v, w))
            if i % 4 == 0:
                fr = Image.fromarray(env.render())
                ImageDraw.Draw(fr).text((8, 8), f"{os.path.basename(path)}  cmd v={v:+.2f} w={w:+.2f}  actual v={info['vx']:+.2f} w={info['wz']:+.2f}", fill=(255, 255, 0))
                frames.append(np.array(fr))
            if term:
                fell = True
                break
        if fell:
            break
    imageio.mimsave(out + "_video.mp4", frames, fps=25)
    print("動画：", out + "_video.mp4", "（転んだ）" if fell else "（最後まで立った）")
print("グラフ：", out + "_curve.png", f"最新 {ys[-1]:.1f} 秒")
