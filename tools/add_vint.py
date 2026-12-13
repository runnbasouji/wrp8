"""16 入力の AI に 17 個目の入力（速さの遅れをためた値）を足す「手術」
  python tools/add_vint.py runs/full_drive4/ckpt_XXX_steps runs/full_drive5_init/init
新しい入力への重みは 0 にするので、手術の直後は前と全く同じ動きをする（そこから学習で使い方を覚える）
"""
import os
import pickle
import sys

import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrp8_env import WRP8Env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(dst), exist_ok=True)
old = PPO.load(src + ".zip", device="cpu")
with open(src + "_vecnorm.pkl", "rb") as f:
    onorm = pickle.load(f)
assert onorm.obs_rms.mean.shape[0] == 16

venv = DummyVecEnv([lambda: WRP8Env(task="drive", vint=True)])
norm = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=onorm.clip_obs, gamma=onorm.gamma)
norm.obs_rms.mean = np.append(onorm.obs_rms.mean, 0.0)
norm.obs_rms.var = np.append(onorm.obs_rms.var, 1.0)
norm.obs_rms.count = onorm.obs_rms.count
norm.ret_rms = onorm.ret_rms

n_envs = 6
new = PPO("MlpPolicy", norm, device="cpu", verbose=0,
          n_steps=max(256, 16384 // n_envs), batch_size=4096, n_epochs=5,
          learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
          ent_coef=0.0, max_grad_norm=0.5,
          policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[256, 256]),
                             activation_fn=torch.nn.Tanh, log_std_init=-0.5))
osd, nsd = old.policy.state_dict(), new.policy.state_dict()
for k, v in osd.items():
    if nsd[k].shape == v.shape:
        nsd[k] = v.clone()
    else:                                 # 1 層目：入力が 1 列増える → 0 の列を足す
        assert nsd[k].shape[1] == v.shape[1] + 1, k
        nsd[k] = torch.cat([v, torch.zeros(v.shape[0], 1)], dim=1)
        print("広げた：", k, tuple(v.shape), "→", tuple(nsd[k].shape))
new.policy.load_state_dict(nsd)
new.num_timesteps = old.num_timesteps

# 確かめ：17 個目が何でも、前と同じ答えになるか
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(100):
    o16 = (onorm.obs_rms.mean + np.sqrt(onorm.obs_rms.var) * rng.normal(size=16)).astype(np.float32)
    o17 = np.append(o16, rng.normal()).astype(np.float32)
    a_old, _ = old.predict(onorm.normalize_obs(o16[None]), deterministic=True)
    a_new, _ = new.predict(norm.normalize_obs(o17[None]), deterministic=True)
    worst = max(worst, float(np.abs(a_old - a_new).max()))
print(f"手術の前後の差：最大 {worst:.1e}（0 に近ければ OK）")
new.save(dst + ".zip")
norm.save(dst + "_vecnorm.pkl")
print("保存：", dst)
