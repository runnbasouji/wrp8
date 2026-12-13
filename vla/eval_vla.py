"""WRP8-VLA（SmolVLA を学習したもの）をシミュの部屋で走らせて、お手本と比べる（M6）
  C:\\Python312\\lerobot_env\\Scripts\\python.exe vla/eval_vla.py --policy C:/wrp8/vla_ckpt/pretrained_model --episodes 20
・部屋と指示は datagen.py と同じ作り方（評価用に、学習に使っていない seed を使う）
・VLA の出力 (v, ω) は実機と同じ流れで使う：車輪の制限（外側 0.28 m/s）→ 加速度の制限 →（--safety なら深度の安全装置）
・結果：成功・ぶつかり・詰まり・かかった時間。お手本（部屋の地図を知っている）も同じ部屋で走らせて並べる
・--video で 1 回目の様子を mp4 に（左：RGB、右：深度、上に指示と v, ω）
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

CAM1, CAM2, STATE = "observation.images.camera1", "observation.images.camera2", "observation.state"


def load_policy(path, n_action_steps, device=None):
    """SmolVLA でも X-VLA でも読める（config.json の type で種類を選ぶ）"""
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class
    from lerobot.configs.policies import PreTrainedConfig
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")   # Jetson は GPU、PC は CPU
    # 学習時の設定（device=cuda）のままだと、読み込みの一瞬に GPU のメモリがあふれた（Jetson は 7.4GB を CPU と共有）
    # → いったん CPU で読み込んでから GPU に移す
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    print(f"VLA の種類：{cfg.type}", flush=True)
    policy.config.n_action_steps = n_action_steps        # 何コマごとに考え直すか（50 だと 5 秒ずっと同じ計画）
    policy.config.device = device
    policy.to(device).eval()
    if device == "cuda":
        torch.cuda.empty_cache()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    print(f"VLA を {device} で動かす", flush=True)
    return policy, pre, post


def to_tensor_img(a):
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def run(idx, seed, driver, policy=None, pre=None, post=None, safety=None, video=None):
    """driver = "vla" か "expert"。同じ idx・seed なら同じ部屋・同じ指示・同じスタート"""
    rng = np.random.default_rng(seed * 100000 + idx)
    room = G.Room(rng)
    m = mujoco.MjModel.from_xml_string(room.xml())
    m.mat_rgba[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")] = np.append(rng.uniform(0.5, 1.0, 3), 1)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 240, 320)
    vopt = mujoco.MjvOption()
    vopt.geomgroup[1] = 0
    task = G.make_task(rng, room)
    for _ in range(200):                                  # datagen と同じ選び方（ふつうのスタートだけ）
        x, y = rng.uniform(-room.L + 0.5, room.L - 0.5, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        if room.clearance(x, y) > 0.3:
            break
    pose, vw, state, pitch = [x, y, yaw], (0.0, 0.0), {}, 0.0
    if policy is not None:
        policy.reset()
    n = int(task["T"] * 1.5 / G.DT)                       # お手本の 1.5 倍の時間まで待つ
    success = collided = False
    hist, stuck, frames, t_inf = [], 0, [], []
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
        if driver == "expert":
            a = G.expert(task, room, pose, vw, k * G.DT, state)
        else:
            obs = {CAM1: to_tensor_img(rgb), CAM2: to_tensor_img(depth_to_rgb(dep)),
                   STATE: torch.tensor([vw], dtype=torch.float32), "task": [task["text"]]}
            t0 = time.time()
            with torch.inference_mode():
                act = post(policy.select_action(pre(obs)))
            t_inf.append(time.time() - t0)
            a = tuple(float(v) for v in act.reshape(-1)[:2])
            a = limit_wheels(float(np.clip(a[0], G.V_MIN, G.V_MAX)), float(np.clip(a[1], -G.W_MAX, G.W_MAX)))
        if safety is not None:
            safety.set_pitch(8.0 + math.degrees(pitch))
            a = safety.filter(a[0], a[1], dep)[:2]
        a = G.limit(vw, a)
        if video is not None:
            frames.append((rgb, depth_to_rgb(dep), a))
        for _ in range(10):
            pose[2] = G.wrap(pose[2] + a[1] * G.DT / 10)
            pose[0] += a[0] * math.cos(pose[2]) * G.DT / 10
            pose[1] += a[0] * math.sin(pose[2]) * G.DT / 10
        vw = a
        if room.clearance(pose[0], pose[1]) < -0.02:
            collided = True
            break
        hist.append((pose[0], pose[1]))
        if len(hist) > 30 and math.hypot(hist[-1][0] - hist[-30][0], hist[-1][1] - hist[-30][1]) < 0.05:
            stuck += 1
        if task["kind"] == "goto":
            tg = task["target"]
            if math.hypot(tg["x"] - pose[0], tg["y"] - pose[1]) - tg["r"] < 0.40:
                state.setdefault("arrived_vla", k * G.DT)
                if abs(vw[0]) < 0.03 and k * G.DT - state["arrived_vla"] > 1.0:   # 着いて止まった
                    success = True
                    break
    if task["kind"] != "goto":
        success = not collided
    r.close()
    if video is not None and frames:
        write_video(video, frames, task["text"])
    return dict(episode=idx, driver=driver, kind=task["kind"], text=task["text"], success=bool(success),
                collided=bool(collided), stuck_steps=stuck, time_s=round((k + 1) * G.DT, 1),
                infer_s=round(float(np.mean(t_inf)), 3) if t_inf else None)


def write_video(path, frames, text):
    import imageio
    from PIL import Image, ImageDraw
    out = []
    for rgb, dg, a in frames:
        im = Image.fromarray(np.hstack([rgb, dg]))
        ImageDraw.Draw(im).text((6, 6), f"{text}   v={a[0]:+.2f} w={a[1]:+.2f}", fill=(255, 255, 0))
        out.append(np.array(im))
    imageio.mimsave(path, out, fps=10, macro_block_size=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="pretrained_model のフォルダ")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=7, help="学習データ（seed 0）と別の部屋にする")
    p.add_argument("--replan", type=int, default=10, help="何コマ（0.1 秒）ごとに VLA が考え直すか")
    p.add_argument("--safety", action="store_true", help="深度の安全装置を通す（実機と同じ）")
    p.add_argument("--video", default=None)
    p.add_argument("--out", default="vla_eval.jsonl")
    a = p.parse_args()
    policy, pre, post = load_policy(a.policy, a.replan)
    safety = None
    if a.safety:
        from safety import DepthSafety, SafetyConfig
        safety = DepthSafety(SafetyConfig(cam_h=0.26))
    rows = []
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(a.episodes):
            for drv in ("expert", "vla"):
                res = run(i, a.seed, drv, policy, pre, post, safety,
                          video=a.video if (drv == "vla" and i == 0) else None)
                res["safety"] = a.safety
                rows.append(res)
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{i:3d} {drv:6s} {res['kind']:7s} 成功 {res['success']!s:5s} ぶつかり {res['collided']!s:5s} "
                      f"詰まり {res['stuck_steps']:3d} {res['time_s']:5.1f}s"
                      + (f"  推論 {res['infer_s']}s/回" if res['infer_s'] else "") + f"  「{res['text']}」", flush=True)
    for drv in ("expert", "vla"):
        r = [x for x in rows if x["driver"] == drv]
        g = [x for x in r if x["kind"] == "goto"]
        print(f"[{drv}] 成功 {sum(x['success'] for x in r)}/{len(r)}  うち目的地 {sum(x['success'] for x in g)}/{len(g)}  "
              f"ぶつかり {sum(x['collided'] for x in r)}  詰まり合計 {sum(x['stuck_steps'] for x in r)}")


if __name__ == "__main__":
    main()
