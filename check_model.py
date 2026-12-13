"""モデルが正しいか確かめる（学習の前に 1 回だけ実行）
   python check_model.py
設計ファイルの数値（robot_params.yaml）と比べて、ずれていないか表示します。
"""
import time
import numpy as np
import mujoco
import sys
from wrp8_env import WRP8Env, leg_qpos, XML, XMLS

if len(sys.argv) > 1:
    XML = XMLS[sys.argv[1]]          # python check_model.py simple
print("モデル：", XML)
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
print(f"全体の質量 = {mujoco.mj_getTotalmass(m):.3f} kg  （推測値。実物を量ったら wrp8.xml を直す）")

jq = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
TABLE = {30: 159, 50: 187, 57: 196, 70: 210}          # ばね（穴1）の長さ（mm）、yaml の表
HIP_H = {28: 366.8, 40: 320.5, 50: 277.1, 57: 242.8, 72: 152.9}  # 設計の腰の高さ

print("\n θ   |ループのずれ| 車輪の前後 | 腰の高さ(設計) | ばね長(表)   | ばねの力")
ok = True
for deg in [28, 30, 40, 50, 57, 70, 72]:
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.0                       # 宙に浮かせて形だけ見る
    th = np.radians(deg)
    for s in "lr":
        h, k, l, _ = leg_qpos(th)
        d.qpos[jq("hip_" + s)], d.qpos[jq("knee_" + s)], d.qpos[jq("link_" + s)] = h, k, l
    mujoco.mj_forward(m, d)
    # 四節リンクの閉じ具合：リンク先端 と すねの Q
    tip = d.xpos[bid("link_l")] + d.xmat[bid("link_l")].reshape(3, 3) @ np.array([-0.11623, 0, -0.15407])
    err = np.linalg.norm(tip - d.site_xpos[sid("q_shin_l")]) * 1000
    wheel = d.xpos[bid("wheel_l")] - d.xpos[bid("torso")]
    hip_h = (-wheel[2] + 0.0325) * 1000
    L = d.sensor("spring_len_l").data[0] * 1000
    F = 29 + 1.19 * (L - 150)
    tab = f"{TABLE[deg]}" if deg in TABLE else "-"
    des = f"{HIP_H[deg]:.1f}" if deg in HIP_H else "-"
    print(f"{deg:3d}° | {err:7.3f} mm | {wheel[0]*1000:7.1f} mm | {hip_h:6.1f} ({des:>5}) | {L:6.1f} ({tab:>3}) | {F:5.1f} N")
    if err > 0.05:
        ok = False
    if deg in TABLE and abs(L - TABLE[deg]) > 1.5:
        ok = False
    if deg in HIP_H and abs(hip_h - HIP_H[deg]) > 0.5:
        ok = False
print("\n形のチェック：", "OK（設計どおり）" if ok else "ずれあり！ 上の表を確認")

# 環境が動くか（ランダムな行動で）
env = WRP8Env(randomize=True, model=sys.argv[1] if len(sys.argv) > 1 else None)
obs, _ = env.reset(seed=0)
t0 = time.time()
n, falls = 0, 0
for i in range(2000):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert np.all(np.isfinite(obs)), "観測に NaN が出た"
    n += 1
    if term or trunc:
        falls += term
        env.reset()
dt = time.time() - t0
print(f"環境テスト OK：{n} ステップ（= {n/100:.0f} 秒ぶん）を {dt:.1f} 秒で計算 → {n/dt:.0f} ステップ/秒（1 コア）")
print(f"でたらめに動かすと {falls} 回転んだ（学習前なので当たり前）")
