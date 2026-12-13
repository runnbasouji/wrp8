"""公開用の動画：見た目の形（STL）を単純な箱に置きかえて撮る。物理（当たり・重さ）は同じ。
  python tools/render_plain.py runs/full_drive7/ckpt_44012150_steps out.mp4 --script motions
"""
import argparse
import os
import sys

import imageio_ffmpeg
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env  # noqa: E402


def quat_rot(q, v):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3) @ v


def plainify(model):
    """mesh の見た目を、その外側の箱（geom_aabb）に置きかえる。見た目だけ（contype 0・mass 0）なので物理は変わらない"""
    n = 0
    for i in range(model.ngeom):
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        c, h = model.geom_aabb[i, :3].copy(), model.geom_aabb[i, 3:].copy()
        model.geom_pos[i] = model.geom_pos[i] + quat_rot(model.geom_quat[i], c)
        model.geom_type[i] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[i] = np.maximum(h, 1e-3)
        model.geom_dataid[i] = -1
        n += 1
    return n


SCRIPTS = {
    "balance": [(0.0, 0.0, 10.0)],
    "motions": [(0.0, 0.0, 3.0), (0.15, 0.0, 4.0), (0.0, 0.0, 2.0), (-0.10, 0.0, 3.0),
                (0.0, 0.0, 2.0), (0.0, 1.0, 3.0), (0.0, -1.0, 3.0), (0.0, 0.0, 2.0)],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--script", default="motions", choices=list(SCRIPTS))
    p.add_argument("--random", action="store_true")
    a = p.parse_args()

    env = WRP8Env(task="drive", randomize=a.random, pushes=a.random, model="full")
    print("箱に置きかえた形の数:", plainify(env.model))
    norm = VecNormalize.load(a.run + "_vecnorm.pkl", DummyVecEnv([lambda: WRP8Env()]))
    norm.training = False
    pol = PPO.load(a.run + ".zip", device="cpu")

    obs, _ = env.reset(seed=1)
    fps = 50
    w = imageio_ffmpeg.write_frames(a.out, (640, 480), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                    output_params=["-crf", "23", "-movflags", "+faststart"])
    w.send(None)
    falls, step = 0, 0
    for vx, yaw, sec in SCRIPTS[a.script]:
        for _ in range(int(sec * 100)):
            env.cmd_goal = np.array([vx, yaw])
            act, _ = pol.predict(norm.normalize_obs(obs[None]), deterministic=True)
            obs, r, term, trunc, info = env.step(act[0])
            if step % 2 == 0:
                w.send(np.ascontiguousarray(env.render()))
            step += 1
            if term or trunc:
                falls += int(term)
                obs, _ = env.reset()
    w.close()
    print(f"転んだ回数：{falls}　→ {a.out}")


if __name__ == "__main__":
    main()
