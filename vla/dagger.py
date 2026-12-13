"""DAgger（ダガー）のデータ集め：VLA が運転して、お手本が「ここならこう動く」という正解を付ける
  ~/vla_venv/bin/python vla/dagger.py --policy ~/wrp8/vla_ckpt2/pretrained_model --episodes 300 --out ~/wrp8/dagger1
・まねっこ学習（お手本の道だけ見て学ぶ）の弱点：少しずれると戻り方を知らない → ぶつかる
  → VLA 自身がずれた場面で、お手本の正解を集めて、元のデータに足して学習し直す
・動かすのは 1 秒（10 コマ）ごとに、確率 beta でお手本、1-beta で VLA（VLA だけだとすぐぶつかって先の場面が集まらない）
・記録する「正解」はいつもお手本の動き（datagen.py と同じ形で保存 → to_lerobot.py でそのまま変換できる）
・部屋は学習（seed 0）・評価（seed 7）と別の seed 11
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import mujoco
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "jetson"))
import datagen as G
from to_lerobot import depth_to_rgb
from wrp8_uart import limit_wheels
from eval_vla import load_policy, to_tensor_img, CAM1, CAM2, STATE


LIVE = "/dev/shm/wrp8_live.jpg"        # live_view.py がこの画像をブラウザに流す


def write_live(rgb, dep_rgb, text, info):
    """今のコマ（左：カメラ、右：深度）に文字を書いて保存（読み途中を見せないよう、別名で書いてから置き換える）"""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.hstack([rgb, dep_rgb])).resize((960, 360))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 960, 44], fill=(0, 0, 0))
    dr.text((8, 4), text, fill=(255, 255, 0))
    dr.text((8, 24), info, fill=(255, 255, 255))
    im.save(LIVE + ".tmp.jpg", quality=80)
    os.replace(LIVE + ".tmp.jpg", LIVE)


def run_episode(idx, rng, out_dir, policy, pre, post, beta, live=False):
    room = G.Room(rng)
    m = mujoco.MjModel.from_xml_string(room.xml())
    m.mat_rgba[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")] = np.append(rng.uniform(0.5, 1.0, 3), 1)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 240, 320)
    vopt = mujoco.MjvOption()
    vopt.geomgroup[1] = 0
    task = G.make_task(rng, room)
    stuck_start = rng.random() < 0.15                     # datagen と同じ：15% は障害物の目の前から
    for _ in range(200):
        x, y = rng.uniform(-room.L + 0.5, room.L - 0.5, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        c = room.clearance(x, y)
        if stuck_start:
            fx, fy = x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw)
            if 0.03 < c < 0.2 and room.clearance(fx, fy) < 0.0:
                break
        elif c > 0.3:
            break
    pose, vw, state, pitch = [x, y, yaw], (0.0, 0.0), {}, 0.0
    policy.reset()
    frames, depths, states, actions = [], [], [], []
    n = int(task["T"] * 1.5 / G.DT)
    success = collided = False
    use_expert, n_vla = False, 0
    t_inf = []
    for k in range(n):
        pitch = 0.9 * pitch + rng.normal(0, 0.01)
        d.qpos[0:3] = [pose[0], pose[1], G.BODY_Z]
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.array([0.0, G.CAM_PITCH0 + pitch, pose[2]]), "xyz")
        d.qpos[3:7] = q
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="hp60c", scene_option=vopt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera="hp60c", scene_option=vopt)
        dep = G.depth_noise(rng, r.render()[::2, ::2].copy())
        r.disable_depth_rendering()
        # 正解（お手本）：いつも計算して記録する
        a_exp = G.limit(vw, G.expert(task, room, pose, vw, k * G.DT, state))
        frames.append(rgb)
        depths.append(dep)
        states.append(vw)
        actions.append(a_exp)
        # VLA の動き（VLA は毎コマ呼ぶ：中の「計画」を進めるため）
        obs = {CAM1: to_tensor_img(rgb), CAM2: to_tensor_img(depth_to_rgb(dep)),
               STATE: torch.tensor([vw], dtype=torch.float32), "task": [task["text"]]}
        t0 = time.time()
        with torch.inference_mode():
            act = post(policy.select_action(pre(obs)))
        t_inf.append(time.time() - t0)
        av = tuple(float(v) for v in act.reshape(-1)[:2])
        av = limit_wheels(float(np.clip(av[0], G.V_MIN, G.V_MAX)), float(np.clip(av[1], -G.W_MAX, G.W_MAX)))
        av = G.limit(vw, av)
        # 1 秒ごとに、だれが運転するかを決め直す
        if k % 10 == 0:
            use_expert = rng.random() < beta
        a = a_exp if use_expert else av
        n_vla += 0 if use_expert else 1
        if live:
            who = "EXPERT" if use_expert else "VLA"
            write_live(rgb, depth_to_rgb(dep), f"ep {idx}  {task['text']}",
                       f"t={k * G.DT:4.1f}s  driver={who}  VLA v={av[0]:+.2f} w={av[1]:+.2f}   "
                       f"EXPERT v={a_exp[0]:+.2f} w={a_exp[1]:+.2f}")
        for _ in range(10):
            pose[2] = G.wrap(pose[2] + a[1] * G.DT / 10)
            pose[0] += a[0] * math.cos(pose[2]) * G.DT / 10
            pose[1] += a[0] * math.sin(pose[2]) * G.DT / 10
        vw = a
        if room.clearance(pose[0], pose[1]) < -0.02:
            collided = True                               # ぶつかる直前までの場面と正解は残す
            break
        if task["kind"] == "goto" and "arrived" in state and k * G.DT - state["arrived"] > 1.0:
            success = True
            break
    if task["kind"] != "goto":
        success = not collided
    r.close()
    import imageio
    name = f"ep_{idx:05d}"
    imageio.mimsave(os.path.join(out_dir, name + "_rgb.mp4"), frames, fps=10, quality=7, macro_block_size=8)
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), depth=np.array(depths),
                        state=np.array(states, np.float32), action=np.array(actions, np.float32))
    return dict(episode=idx, text=task["text"], kind=task["kind"], frames=len(frames), success=bool(success),
                collided=bool(collided), stuck_start=bool(stuck_start), noisy=False, dagger=True, beta=beta,
                vla_frac=round(n_vla / max(1, len(frames)), 2), stuck_steps=0, recoveries=state.get("recoveries", 0),
                room_L=room.L, n_obstacles=len(room.obstacles), n_targets=len(room.targets),
                infer_s=round(float(np.mean(t_inf)), 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--out", default="dagger1")
    p.add_argument("--start", type=int, default=10000, help="ファイル名の番号（元データの 0〜499 とかぶらないように）")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--beta", type=float, default=0.3, help="お手本が運転する割合")
    p.add_argument("--replan", type=int, default=10)
    p.add_argument("--live", action="store_true", help="今のコマを /dev/shm に書く（live_view.py で見る）")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    policy, pre, post = load_policy(a.policy, a.replan)
    done = set()
    meta_path = os.path.join(a.out, "episodes.jsonl")
    if os.path.exists(meta_path):                         # 止まっても続きから
        done = {json.loads(l)["episode"] for l in open(meta_path, encoding="utf-8")}
    with open(meta_path, "a", encoding="utf-8") as f:
        for i in range(a.start, a.start + a.episodes):
            if i in done:
                continue
            rng = np.random.default_rng(a.seed * 100000 + i)
            meta = run_episode(i, rng, a.out, policy, pre, post, a.beta, a.live)
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i:5d} {meta['kind']:8s} {meta['frames']:4d} コマ  VLA {meta['vla_frac']:.2f}  成功 {meta['success']!s:5s} "
                  f"ぶつかり {meta['collided']!s:5s}  「{meta['text']}」", flush=True)


if __name__ == "__main__":
    main()
