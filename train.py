"""PPO で学習する
  ① バランスだけ   python train.py --task balance --steps 5000000
  ② 走行も         python train.py --task drive --steps 20000000 --load runs/balance/final
途中で止めても runs/<名前>/ckpt_*.zip が残ります。
"""
import argparse
import os

import torch
from stable_baselines3 import PPO
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from wrp8_env import WRP8Env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["balance", "drive"], default="balance")
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=os.cpu_count())
    p.add_argument("--load", default=None, help="続きから学習：runs/xxx/final（.zip なし）")
    p.add_argument("--lr", type=float, default=None, help="学習率を変える（仕上げは 1e-4 など。ふつうは 3e-4）")
    p.add_argument("--resume", action="store_true",
                   help="走行の AI の続き：観測の正規化と「ためし」の大きさをリセットしない")
    p.add_argument("--name", default=None)
    p.add_argument("--model", choices=["full", "simple"], default=None, help="ロボットのモデル（ふつうは full）")
    a = p.parse_args()
    name = a.name or a.task
    out = os.path.join("runs", name)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)

    venv = make_vec_env(WRP8Env, n_envs=a.envs, env_kwargs=dict(task=a.task, model=a.model),
                        monitor_kwargs=dict(info_keywords=("track",)),
                        vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="spawn"))
    if a.load:
        venv = VecNormalize.load(a.load + "_vecnorm.pkl", venv)
        venv.training = True
        if a.task == "drive" and not a.resume:
            # バランスだけの学習では「指令」（観測 10, 11）がいつも 0 → ばらつきが 0 と記録されている。
            # そのままだと小さな指令でも ±10 に拡大されて AI が混乱するので、ふつうの幅に戻す
            venv.obs_rms.mean[10:12] = 0.0
            venv.obs_rms.var[10:12] = np.maximum(venv.obs_rms.var[10:12], 0.1)
        model = PPO.load(a.load + ".zip", env=venv, device="cpu")
        if a.task == "drive" and not a.resume:
            # バランスだけの AI は「ためし」がとても小さい（std 0.2）→ 新しい動きを覚えにくいので少し広げる
            import torch as _t
            with _t.no_grad():
                model.policy.log_std.fill_(float(np.log(0.35)))
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy", venv, device="cpu", verbose=1,
            n_steps=max(256, 16384 // a.envs), batch_size=4096, n_epochs=5,
            learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=0.5,
            # 方策は 64×2 層（ESP32 に載る大きさ）。価値関数は大きくてよい
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[256, 256]),
                               activation_fn=torch.nn.Tanh, log_std_init=-0.5),
        )
    if a.lr is not None:
        from stable_baselines3.common.utils import get_schedule_fn
        model.learning_rate = a.lr
        model.lr_schedule = get_schedule_fn(a.lr)
        print("学習率：", a.lr)
    # 記録は progress.csv に（TensorBoard は日本語のフォルダ名だと失敗することがある）
    model.set_logger(configure(out, ["stdout", "csv"]))

    class SaveNorm(CheckpointCallback):
        def _on_step(self):
            r = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                venv.save(os.path.join(out, f"ckpt_{self.num_timesteps}_steps_vecnorm.pkl"))
            return r

    class Curriculum(BaseCallback):
        """走行の指令を小さく始めて、うまく立てるようになったら大きくする。
        平均 8 秒以上立てたら +0.05、4 秒未満なら −0.05（0.2〜1.0）。
        押しや重さのゆらしがあるので、バランスだけでも平均 10〜14 秒くらいが上限"""
        def __init__(self):
            super().__init__()
            self.s = 0.2 if (a.task == "drive" and not a.resume) else 1.0   # 続きなら最初から全部の大きさ

        def _on_training_start(self):
            venv.env_method("set_cmd_scale", self.s)

        def _on_rollout_end(self):
            buf = self.model.ep_info_buffer
            if a.task == "drive" and len(buf) >= 20:
                mean_len = np.mean([e["l"] for e in buf])
                track = np.mean([e.get("track", 0.0) for e in buf])
                # 「転ばない」だけでなく「指令についていけている」ときだけ大きくする
                if mean_len > 800 and track > 0.6:
                    self.s = min(1.0, self.s + 0.05)
                elif mean_len < 400 or track < 0.35:
                    self.s = max(0.2, self.s - 0.05)
                venv.env_method("set_cmd_scale", self.s)
                self.logger.record("train/track", track)
            self.logger.record("train/cmd_scale", self.s)

        def _on_step(self):
            return True

    cb = CallbackList([SaveNorm(save_freq=max(1, 500_000 // a.envs), save_path=out, name_prefix="ckpt"), Curriculum()])
    model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=a.load is None)
    model.save(os.path.join(out, "final"))
    venv.save(os.path.join(out, "final_vecnorm.pkl"))
    print("保存しました：", os.path.join(out, "final.zip"))


if __name__ == "__main__":
    main()
