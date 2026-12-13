"""基本の動き（止まる・前・後ろ・左に曲がる・右に曲がる）のテスト
  python tools/eval_motions.py runs/xxx/ckpt [--video out.mp4] [--random]
決まった順番で指令を出して、ついていけたか（速さの誤差）と転んだかを表にする
"""
import argparse
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env, load_policy

STEPS = [("止まる", 0.0, 0.0, 3), ("前へ 0.15", 0.15, 0.0, 4), ("止まる", 0.0, 0.0, 2), ("後ろへ 0.15", -0.15, 0.0, 4),
         ("止まる", 0.0, 0.0, 2), ("左に曲がる", 0.0, 0.8, 4), ("右に曲がる", 0.0, -0.8, 4), ("前へ 0.25", 0.25, 0.0, 4),
         ("前＋左", 0.15, 0.6, 4), ("止まる", 0.0, 0.0, 3)]

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--video", default=None)
p.add_argument("--random", action="store_true")
a = p.parse_args()

pol = load_policy(a.run)
print(f"入力 {pol.n} 個の AI")
env = WRP8Env(task="drive", randomize=a.random, pushes=False)
obs, _ = env.reset(seed=3)
env._new_cmd = lambda: None           # 指令はこのテストが決める
frames, fell = [], False
print(f"{'動き':10s} {'目標 速さ':>9s} {'実際':>7s} {'目標 旋回':>9s} {'実際':>7s}")
for name, vx, wz, sec in STEPS:
    env.cmd_goal = np.array([vx, wz])
    vs, ws = [], []
    for i in range(int(sec * 100)):
        obs, r, term, trunc, info = env.step(pol(obs))
        if i >= int(sec * 100) // 2:            # 後半（落ち着いたところ）で測る
            vs.append(info["vx"]); ws.append(info["wz"])
        if a.video and i % 2 == 0:
            frames.append(env.render())
        if term:
            fell = True
            break
    print(f"{name:10s} {vx:+9.2f} {np.mean(vs) if vs else float('nan'):+7.2f} {wz:+9.2f} {np.mean(ws) if ws else float('nan'):+7.2f}"
          + ("  ← 転んだ" if fell else ""))
    if fell:
        break
print("結果：", "最後まで転ばなかった" if not fell else "途中で転んだ")
if a.video:
    import imageio
    imageio.mimsave(a.video, frames, fps=50)
    print("動画：", a.video)
