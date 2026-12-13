"""安全装置（jetson/safety.py）を、シミュのロボットのカメラ（hp60c、HP60C と同じ位置・画角）の深度で試す
・ロボットをつり合いの姿勢で立たせ、前に距離の分かった箱を置く → 安全装置の距離と本当の距離を比べる
・HP60C と同じく 160×120（640×480 を 4 つおき）、0.2m より近い・4m より遠いは 0（測れない）
  python tools/safety_sim_test.py
"""
import os
import sys

import numpy as np
import mujoco
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "jetson"))
import wrp8_env
from wrp8_env import WRP8Env
from safety import DepthSafety, SafetyConfig

src = open(os.path.join(HERE, "wrp8_full.xml"), encoding="utf-8").read()
box = '<body name="testbox" mocap="true" pos="5 0 0"><geom name="testbox" type="box" size="0.05 0.15 0.15" rgba="0.8 0.2 0.2 1" contype="0" conaffinity="0"/></body>'
tmp = os.path.join(HERE, "_safety_test.xml")
open(tmp, "w", encoding="utf-8").write(src.replace("<worldbody>", "<worldbody>\n" + box, 1))
wrp8_env.XMLS["safetytest"] = tmp
try:
    env = WRP8Env(task="balance", randomize=False, pushes=False, model="safetytest")
    env.reset(seed=0)
finally:
    os.remove(tmp)
m, d = env.model, env.data
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "hp60c")
mujoco.mj_forward(m, d)
cpos, cmat = d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3)
look = -cmat[:, 2]                                   # MuJoCo のカメラは -z の向きを見る
pitch = np.degrees(np.arcsin(-look[2]))
print(f"カメラの高さ {cpos[2]:.3f} m、下向き {pitch:.1f}°（体の傾き {np.degrees(env.pitch_eq):.1f}°）")

r = mujoco.Renderer(m, 480, 640)
r.enable_depth_rendering()


def depth_mm(cx):
    """箱の前の面を、カメラの前 cx m に置いて深度を撮る（光軸方向の距離、HP60C と同じ）"""
    fwd = np.array([look[0], look[1], 0.0]) / np.linalg.norm(look[:2])
    d.mocap_pos[0] = [cpos[0] + fwd[0] * (cx + 0.05), cpos[1] + fwd[1] * (cx + 0.05), 0.15]
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera="hp60c")
    z = r.render()[::4, ::4]
    z = np.where((z < 0.2) | (z > 4.0), 0.0, z)
    return (z * 1000).astype(np.uint16)


cfg = SafetyConfig(cam_h=float(cpos[2]), cam_pitch_deg=float(pitch))
s = DepthSafety(cfg)
print(f"{'箱までの本当の距離':10s} {'安全装置の距離':>8s} {'v 0.20 →':>9s}")
ok = True
for cx in (None, 1.5, 0.8, 0.5, 0.35, 0.21):
    if cx is None:
        d.mocap_pos[0] = [10, 0, 0.15]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="hp60c")
        z = r.render()[::4, ::4]
        dm = (np.where((z < 0.2) | (z > 4.0), 0.0, z) * 1000).astype(np.uint16)
    else:
        dm = depth_mm(cx)
    dist, seen = s.nearest(dm, 0.0, 0.2)
    v, _, why = s.filter(0.2, 0.0, dm)
    good = np.isinf(dist) if cx is None else abs(dist - cx) < 0.05
    if cx is not None and cx < 0.22:
        good = v < 0.02                               # 止める距離 0.20m のすぐ外：ほぼ止まっていれば OK
    ok &= bool(good)
    print(f"{'なし' if cx is None else f'{cx:.2f} m':10s} {dist:8.2f} m {v:+9.3f}  見えた割合 {seen:.0%}  {'OK' if good else 'NG'}")
print("全部 OK" if ok else "NG あり")
