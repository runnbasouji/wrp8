"""ランダム化ありで 30 回試し、すぐ転んだ回と立てた回の「条件」を並べて比べる"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env, TH0
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

run = sys.argv[1]
model = PPO.load(run + ".zip", device="cpu")
norm = VecNormalize.load(run + "_vecnorm.pkl", DummyVecEnv([lambda: WRP8Env()]))
norm.training = False
rows = []
for seed in range(30):
    env = WRP8Env(task="balance", randomize=True, pushes=False)
    obs, _ = env.reset(seed=seed)
    m = env.model
    th0 = np.degrees(env.data.qpos[env.qa["hip_l"]])
    kp = m.actuator_gainprm[env.a_hip[0], 0] / env._gain0[env.a_hip[0], 0]
    mt = m.body_mass[env.torso] / env._mass0[env.torso]
    com = (m.body_ipos[env.torso] - env._ipos0[env.torso]) * 1000
    t = 5.0
    for i in range(500):
        a, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(a[0])
        if term:
            t = i / 100
            break
    rows.append((t, th0, kp, mt, com[0], com[2], env.motor_k.mean(), env.vfac, env.delay_steps * 2,
                 env.model.geom_friction[env.g_wheels[0], 0], env.model.tendon_stiffness[0] / env._kspr0[0]))
rows.sort()
print(" 時間  開始θ  サーボkp 胴の重さ 重心前mm 重心上mm モーター 電圧比 遅れms 摩擦 ばね")
for r in rows:
    print(f"{r[0]:4.1f}  {r[1]:5.1f}  {r[2]:6.2f}  {r[3]:6.2f}  {r[4]:+7.1f}  {r[5]:+7.1f}  {r[6]:5.2f}  {r[7]:5.2f}  {r[8]:4d}  {r[9]:4.2f} {r[10]:4.2f}")
R = np.array(rows)
fail = R[:, 0] < 2
names = ["開始θ", "サーボkp", "胴の重さ", "重心前", "重心上", "モーター", "電圧比", "遅れ", "摩擦", "ばね"]
print("\n転んだ回と立てた回の平均（差が大きいものが怪しい）")
for k, nm in enumerate(names, start=1):
    print(f"  {nm:6s} 転んだ {R[fail, k].mean():7.2f}   立てた {R[~fail, k].mean():7.2f}")
