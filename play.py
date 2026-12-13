"""学習した AI を動かして見る
  動画にする（Colab でも可）  python play.py runs/balance/final --video out.mp4
  画面で見る（自分の PC）     python play.py runs/balance/final --viewer
  前進の指令を固定            python play.py runs/drive/final --video v.mp4 --vx 0.3
最後に「130rpm で足りたか」（車輪がどれだけ最高速に近づいたか）を表示します。
"""
import argparse
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from wrp8_env import WRP8Env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="runs/xxx/final（.zip なし）")
    p.add_argument("--task", default="drive")
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--video", default=None)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--vx", type=float, default=None)
    p.add_argument("--yaw", type=float, default=None)
    p.add_argument("--random", action="store_true", help="ランダム化（押し・質量）をオンにして試す")
    p.add_argument("--model", choices=["full", "simple"], default=None)
    a = p.parse_args()

    env = WRP8Env(task=a.task, randomize=a.random, pushes=a.random, model=a.model)
    norm = VecNormalize.load(a.run + "_vecnorm.pkl", DummyVecEnv([lambda: WRP8Env()]))
    norm.training = False
    model = PPO.load(a.run + ".zip", device="cpu")

    obs, _ = env.reset(seed=1)
    frames, sat, servo, falls = [], [], [], 0
    viewer = None
    if a.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    n = int(a.seconds * 100)
    for i in range(n):
        if a.vx is not None or a.yaw is not None:
            env.cmd_goal = np.array([a.vx or 0.0, a.yaw or 0.0])
        act, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(act[0])
        sat.append(info["wheel_sat"])
        servo.append(np.max(np.abs(env.data.actuator_force[env.a_hip])) / env.model.actuator_forcerange[env.a_hip[0], 1])
        if a.video and i % 2 == 0:
            frames.append(env.render())
        if viewer is not None:
            viewer.sync()
            time.sleep(0.01)
        if term or trunc:
            falls += term
            obs, _ = env.reset()
    sat = np.array(sat)
    print(f"転んだ回数：{falls}")
    print(f"車輪の速さ（最高速＝130rpm を 1 とする）：平均 {sat.mean():.2f}、最大 {sat.max():.2f}")
    print(f"最高速の 90% 以上だった時間：{100*np.mean(sat > 0.9):.1f}%  → 多いならモーターが足りない")
    servo = np.array(servo)
    print(f"サーボの力（上限を 1 とする）：平均 {servo.mean():.2f}、最大 {servo.max():.2f}、"
          f"上限に張りついた時間 {100*np.mean(servo > 0.99):.1f}%")
    if a.video:
        import imageio
        imageio.mimsave(a.video, frames, fps=50)
        print("動画を保存：", a.video)


if __name__ == "__main__":
    main()
