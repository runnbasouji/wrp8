"""バランス AI を使って走らせる「ずらし」方式のテスト
  python tools/bias_drive.py runs/full_balance4/ckpt_12012260_steps [--video out.mp4] [--random]
・前後：バランス AI に見せる車輪の速さを「実際 − 目標」にずらす → 目標の速さで止まろうとする = その速さで進む
・旋回：左右の車輪の電圧に反対向きの差を足す（ジャイロの z を見る P 制御）
"""
import argparse
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env, W_NL, WHEEL_R
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

TRACK_HALF = 0.143               # 車輪の左右の間隔の半分（m）

STEPS = [("止まる", 0.0, 0.0, 3), ("前へ 0.15", 0.15, 0.0, 5), ("止まる", 0.0, 0.0, 3), ("後ろへ 0.15", -0.15, 0.0, 5),
         ("止まる", 0.0, 0.0, 3), ("左に曲がる", 0.0, 0.8, 4), ("右に曲がる", 0.0, -0.8, 4), ("前へ 0.25", 0.25, 0.0, 5),
         ("前＋左", 0.15, 0.6, 4), ("止まる", 0.0, 0.0, 3)]


class BiasDriver:
    def __init__(self, run, k_v=0.6, k_w=0.15, ff_w=1.0, ramp=0.001):
        self.ramp = ramp                                              # 1 回（0.01 秒）あたりの速さの変化 = 0.1 m/s²
        self.model = PPO.load(run + ".zip", device="cpu")
        self.norm = VecNormalize.load(run + "_vecnorm.pkl", DummyVecEnv([lambda: WRP8Env()]))
        self.norm.training = False
        self.k_v, self.k_w, self.ff_w = k_v, k_w, ff_w
        self.v_ref = 0.0
        self.w_ref = 0.0
        self.iv = self.iw = 0.0
        self.ki_v, self.ki_w = 0.4, 0.3
        self.t = 0.0
        self.v_est = 0.0

    def act(self, obs, v_cmd, w_cmd):
        o = obs.copy()
        # 旋回の情報はバランス AI に見せない（学習で見たことがないので混乱する）
        o[2] = 0.0                                   # ジャイロの z（旋回の速さ）
        o[6:8] = o[6:8].mean()                       # 車輪の速さは左右の平均
        o[12:14] = o[12:14].mean()                   # 前回の車輪の行動も平均
        # 前後：車輪の速さの観測を「目標の速さ」だけずらす（v = ω_wheel × r）
        self.v_ref += np.clip(v_cmd - self.v_ref, -self.ramp, self.ramp)
        self.t += 0.01
        v_now = obs[6:8].mean() * W_NL * WHEEL_R                      # エンコーダーから出した今の速さ
        self.v_est += (v_now - self.v_est) * 0.01 / 0.3               # 0.3 秒でならす（体のゆれを消す）
        if self.t > 1.5:                                              # 立ち上がりのゆれが収まってから
            self.iv = np.clip(self.iv + (self.v_ref - self.v_est) * 0.01, -0.08, 0.08)   # ずれを少しずつ足し込む（I 制御）
        wheel_ref = (self.k_v * self.v_ref + self.ki_v * self.iv) / WHEEL_R / W_NL
        o[6:8] = o[6:8] - wheel_ref
        o[10:12] = 0.0                                                # 指令の入力は 0（バランスの学習と同じ）
        a, _ = self.model.predict(self.norm.normalize_obs(o[None]), deterministic=True)
        a = a[0].copy()
        # 旋回：差をつける。前送り（目標の旋回に必要な車輪速）＋ ジャイロの P。旋回の目標もなめらかに（1 rad/s²）
        self.w_ref += np.clip(w_cmd - self.w_ref, -0.01, 0.01)
        wheel_diff = self.w_ref * TRACK_HALF / WHEEL_R / W_NL          # 必要な電圧の目安（無負荷速度との比）
        if self.t > 1.5:
            self.iw = np.clip(self.iw + (self.w_ref - obs[2]) * 0.01, -0.5, 0.5)
        u = self.ff_w * wheel_diff + self.k_w * (self.w_ref - obs[2]) + self.ki_w * self.iw
        a[0] -= u                                                      # 左
        a[1] += u                                                      # 右
        return np.clip(a, -1, 1)


def run(drv, env, seed=3, video=None, verbose=True):
    obs, _ = env.reset(seed=seed)
    env._new_cmd = lambda: None
    frames, fell, errs = [], False, []
    if verbose:
        print(f"{'動き':10s} {'目標 速さ':>9s} {'実際':>7s} {'目標 旋回':>9s} {'実際':>7s}")
    for name, vx, wz, sec in STEPS:
        env.cmd_goal = np.array([0.0, 0.0])
        vs, ws = [], []
        for i in range(int(sec * 100)):
            obs, r, term, trunc, info = env.step(drv.act(obs, vx, wz))
            if i >= int(sec * 100) // 2:
                vs.append(info["vx"]); ws.append(info["wz"])
            if video is not None and i % 2 == 0:
                video.append(env.render())
            if term:
                fell = True
                break
        mv, mw = (np.mean(vs) if vs else np.nan), (np.mean(ws) if ws else np.nan)
        errs.append((abs(mv - vx), abs(mw - wz)))
        if verbose:
            print(f"{name:10s} {vx:+9.2f} {mv:+7.2f} {wz:+9.2f} {mw:+7.2f}" + ("  ← 転んだ" if fell else ""))
        if fell:
            break
    return fell, np.nanmean([e[0] for e in errs]), np.nanmean([e[1] for e in errs])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--video", default=None)
    p.add_argument("--random", action="store_true")
    p.add_argument("--kv", type=float, default=1.0)
    p.add_argument("--kw", type=float, default=0.15)
    a = p.parse_args()
    drv = BiasDriver(a.run, k_v=a.kv, k_w=a.kw)
    env = WRP8Env(task="balance", randomize=a.random, pushes=False)
    frames = [] if a.video else None
    fell, ev, ew = run(drv, env, video=frames)
    print(f"結果：{'転んだ' if fell else '最後まで転ばなかった'}  速さの平均誤差 {ev:.3f} m/s  旋回の平均誤差 {ew:.3f} rad/s")
    if a.video:
        import imageio
        imageio.mimsave(a.video, frames, fps=50)
        print("動画：", a.video)
