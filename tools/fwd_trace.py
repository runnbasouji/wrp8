"""前進の指令を長く出して、速さ・傾き・車輪の電圧が時間でどう変わるかを見る
  python tools/fwd_trace.py runs/xxx/ckpt [v]
"""
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env, load_policy

run = sys.argv[1]
v = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
pol = load_policy(run)
for rnd in (False, True):
    env = WRP8Env(task="drive", randomize=rnd, pushes=False)
    obs, _ = env.reset(seed=3)
    env._new_cmd = lambda: None
    env.cmd_goal = np.array([v, 0.0])
    print(f"ランダム化 {rnd}  つり合いの傾き {np.degrees(env.pitch_eq):+.1f}°")
    buf = []
    for i in range(1000):
        act = pol(obs)
        obs, r, term, trunc, info = env.step(act)
        R = env._R()
        buf.append((info["vx"], np.degrees(np.arcsin(-R[2, 0])), act[0], act[1], obs[6], env.track_v))
        if i % 100 == 99:
            b = np.array(buf); buf = []
            print(f"  t={(i+1)/100:4.1f}s 速さ {b[:,0].mean():+.3f}  傾き {b[:,1].mean():+.2f}°  電圧 L{b[:,2].mean():+.2f} R{b[:,3].mean():+.2f}  車輪速obs {b[:,4].mean():+.3f}  ごほうび(速さ) {b[:,5].mean():.2f}")
        if term:
            print("  転んだ"); break
