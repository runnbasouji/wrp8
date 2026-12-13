"""訓練と同じ条件（ランダム化・押し・5 秒ごとに新しい指令）で、何回転ぶか・どれだけついていけたかを測る
  python tools/robust_test.py runs/xxx/ckpt [回数]
WRP8_VI_TAU を変えて比べられる
"""
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wrp8_env
from wrp8_env import WRP8Env, load_policy

pol = load_policy(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
mode = sys.argv[3] if len(sys.argv) > 3 else "all"     # all / nopush / norand / balpush（止まって押されるだけ）
falls, lens, tracks, errs, why = 0, [], [], [], []
for ep in range(n):
    env = WRP8Env(task="balance" if mode == "balpush" else "drive", randomize=(mode != "norand"),
                  pushes=(mode in ("all", "balpush")))
    if mode == "norand":
        env.pushes = False
    obs, _ = env.reset(seed=1000 + ep)
    for t in range(env.max_steps):
        obs, r, term, trunc, info = env.step(pol(obs))
        if t % 500 > 200:                         # 指令が変わって 2 秒後から測る
            errs.append(abs(info["vx"] - env.cmd[0]))
        if term or trunc:
            break
    if term:                                       # 転ぶ直前の様子：押されていたか・指令・ためた値
        tt = t * env.ctrl_dt
        why.append(f"{tt:4.1f}s 1秒以内の押し{'あり' if (env.pushes and env.push_left > -90) else 'なし'} 指令 v{env.cmd[0]:+.2f} w{env.cmd[1]:+.2f} "
                   f"ためた値 {env.v_int / wrp8_env.VI_SCALE:+.1f} 指令が変わって {(tt % 5):.1f}s"
                   + (f" 押し {np.linalg.norm(env.push_f):.1f}N 前向き成分 {(env._R().T @ env.push_f)[0]:+.1f}N"
                      if env.pushes and env.push_left > -90 else ""))
    falls += int(term)
    lens.append((t + 1) / 100)
    tracks.append(info["track"])
for w in why:
    print("  転んだ：", w)
print(f"[{mode}] VI_TAU={wrp8_env.VI_TAU:g}：{n} 回中 転んだ {falls} 回、平均 {np.mean(lens):.1f} 秒、"
      f"ついていけた度 {np.mean(tracks):.3f}、速さの誤差の平均 {np.mean(errs):.3f} m/s")
