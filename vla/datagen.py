"""WRP8-VLA の学習データをシミュレーションで作る
  python vla/datagen.py --episodes 20 --out vla_data
1 回（エピソード）ごとに：
  ・部屋（壁・障害物・色と形のちがう目標）をランダムに作る
  ・指示（英語の決まった形）を 1 つ選ぶ
  ・お手本（DWA：障害物をよけて目標へ）で動かし、10 回/秒で記録する
記録するもの：RGB（mp4, 320×240）、深度（mm, 160×120, HP60C と同じ 0.2〜4m・ノイズ・穴あり）、
             状態 [前回の v, ω]、お手本の行動 [v, ω]、指示文
ロボットは「指令どおりに動く」と考えて、体の位置を直接動かす（バランスは ESP32 の強化学習の仕事）
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import mujoco

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_XML = os.path.join(SIM, "wrp8_full.xml").replace(os.sep, "/")

DT = 0.1                    # 記録の間隔（10 回/秒）
V_MAX, V_MIN, W_MAX = 0.25, -0.15, 1.0
ACC_V, ACC_W = 0.5, 3.0     # ESP32 側の指令の変化の上限と同じ
ROBOT_R = 0.20              # ロボットの半径（ぶつかり判定）
# 実機と同じ見え方にする：全部品モデル（wrp8_full.xml）のつり合いの姿勢で、カメラは床から 0.257m・下向き 8.2°（tools/safety_sim_test.py）
# 体の原点の高さ BODY_Z は、前に 8.2° 傾けたときにカメラ（前 0.1415・上 0.0347）が 0.257m になる値
CAM_PITCH0 = math.radians(8.2)
BODY_Z = 0.257 - (-0.1415 * math.sin(CAM_PITCH0) + 0.0347 * math.cos(CAM_PITCH0))
HFOV = math.radians(58.3)   # HP60C の横の画角（実機 camera_info：fx 574.3・640 列 → 58.3°。縦は 45.4°）
COLORS = {"red": (0.85, 0.1, 0.1), "blue": (0.1, 0.3, 0.9), "green": (0.1, 0.7, 0.2),
          "yellow": (0.95, 0.85, 0.1), "white": (0.95, 0.95, 0.95), "orange": (1.0, 0.5, 0.05)}
SHAPES = {"box": "box", "cylinder": "cylinder", "ball": "sphere"}


# ------------------------------------------------------------ 部屋を作る
class Room:
    def __init__(self, rng):
        self.rng = rng
        self.L = rng.uniform(2.5, 4.0)          # 部屋の半分の大きさ（m）
        self.obstacles = []                     # (kind, x, y, sx, sy, h)  kind: box / cyl
        self.targets = []                       # dict(color, shape, x, y, r)
        L = self.L
        # 障害物
        for _ in range(rng.integers(3, 9)):
            for _try in range(30):
                x, y = rng.uniform(-L + 0.4, L - 0.4, 2)
                if math.hypot(x, y) < 0.7:
                    continue
                kind = "box" if rng.random() < 0.6 else "cyl"
                sx, sy = rng.uniform(0.08, 0.35, 2)
                if kind == "cyl":
                    sy = sx = min(sx, 0.2)
                if self._free(x, y, max(sx, sy) + 0.25):
                    self.obstacles.append((kind, x, y, sx, sy, rng.uniform(0.15, 0.6)))
                    break
        # 目標（色と形の組み合わせは重ならない）
        combos = [(c, s) for c in COLORS for s in SHAPES]
        rng.shuffle(combos)
        for c, s in combos[: rng.integers(2, 5)]:
            for _try in range(50):
                x, y = rng.uniform(-L + 0.4, L - 0.4, 2)
                r = rng.uniform(0.07, 0.13)
                if math.hypot(x, y) > 0.8 and self._free(x, y, r + 0.45):
                    self.targets.append(dict(color=c, shape=s, x=x, y=y, r=r))
                    break

    def _free(self, x, y, margin):
        for (k, ox, oy, sx, sy, h) in self.obstacles:
            if abs(x - ox) < sx + margin and abs(y - oy) < sy + margin:
                return False
        for t in self.targets:
            if math.hypot(x - t["x"], y - t["y"]) < t["r"] + margin:
                return False
        return True

    def _arrays(self):
        if not hasattr(self, "_bx"):
            b = [(ox, oy, sx, sy) for (k, ox, oy, sx, sy, h) in self.obstacles if k == "box"]
            c = [(ox, oy, sx) for (k, ox, oy, sx, sy, h) in self.obstacles if k != "box"]
            c += [(t["x"], t["y"], t["r"]) for t in self.targets]
            self._bx = np.array(b, float).reshape(-1, 4)
            self._cy = np.array(c, float).reshape(-1, 3)

    def clearance_v(self, x, y):
        """たくさんの点をまとめて計算（numpy）。ロボット中心から一番近いものまで − ロボット半径"""
        self._arrays()
        x = np.asarray(x, float)[..., None]
        y = np.asarray(y, float)[..., None]
        d = self.L - np.maximum(np.abs(x), np.abs(y))[..., 0]
        if len(self._bx):
            dx = np.maximum(np.abs(x - self._bx[:, 0]) - self._bx[:, 2], 0)
            dy = np.maximum(np.abs(y - self._bx[:, 1]) - self._bx[:, 3], 0)
            d = np.minimum(d, np.hypot(dx, dy).min(-1))
        if len(self._cy):
            d = np.minimum(d, (np.hypot(x - self._cy[:, 0], y - self._cy[:, 1]) - self._cy[:, 2]).min(-1))
        return d - ROBOT_R

    def clearance(self, x, y):
        return float(self.clearance_v(x, y))

    def plan(self, start, goal, goal_r):
        """部屋全体で道を探す（A*、10cm の格子）。障害物から 5cm 以上離れた所だけ通る"""
        import heapq
        res = 0.1
        n = int(2 * self.L / res) + 1
        xs = -self.L + res * np.arange(n)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        free = self.clearance_v(X, Y) > 0.05
        # 目標のまわり（着いたと見なす範囲）は通れることにする
        free |= np.hypot(X - goal[0], Y - goal[1]) < goal_r + 0.40
        ij = lambda p: (int(round((p[0] + self.L) / res)), int(round((p[1] + self.L) / res)))
        s, g = ij(start), ij(goal)
        s = (min(max(s[0], 0), n - 1), min(max(s[1], 0), n - 1))
        g = (min(max(g[0], 0), n - 1), min(max(g[1], 0), n - 1))
        free[s] = True
        dist = {s: 0.0}
        prev = {}
        pq = [(0.0, s)]
        nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while pq:
            f, u = heapq.heappop(pq)
            if u == g:
                break
            for di, dj in nb:
                v = (u[0] + di, u[1] + dj)
                if not (0 <= v[0] < n and 0 <= v[1] < n) or not free[v]:
                    continue
                nd = dist[u] + math.hypot(di, dj)
                if nd < dist.get(v, 1e9):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd + math.hypot(v[0] - g[0], v[1] - g[1]), v))
        if g not in prev and g != s:
            return None
        path, u = [], g
        while u != s:
            path.append((xs[u[0]], xs[u[1]]))
            u = prev[u]
        return path[::-1]

    def xml(self):
        rng = self.rng
        L = self.L
        g = []
        wc = rng.uniform(0.6, 0.95, 3)
        for (px, py, sx, sy) in ((L, 0, 0.05, L), (-L, 0, 0.05, L), (0, L, L, 0.05), (0, -L, L, 0.05)):
            g.append(f'<geom type="box" pos="{px} {py} 0.4" size="{sx} {sy} 0.4" rgba="{wc[0]:.2f} {wc[1]:.2f} {wc[2]:.2f} 1"/>')
        for (k, x, y, sx, sy, h) in self.obstacles:
            c = rng.uniform(0.25, 0.65, 3) * np.array([1.0, 0.9, 0.8])      # 灰色〜茶色（目標の色とまぎれない）
            col = f'{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 1'
            if k == "box":
                g.append(f'<geom type="box" pos="{x:.3f} {y:.3f} {h/2:.3f}" size="{sx:.3f} {sy:.3f} {h/2:.3f}" euler="0 0 0" rgba="{col}"/>')
            else:
                g.append(f'<geom type="cylinder" pos="{x:.3f} {y:.3f} {h/2:.3f}" size="{sx:.3f} {h/2:.3f}" rgba="{col}"/>')
        for t in self.targets:
            c = np.clip(np.array(COLORS[t["color"]]) * rng.uniform(0.85, 1.1), 0, 1)
            col = f'{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 1'
            r = t["r"]
            if t["shape"] == "box":
                g.append(f'<geom type="box" pos="{t["x"]:.3f} {t["y"]:.3f} {r:.3f}" size="{r:.3f} {r:.3f} {r:.3f}" rgba="{col}"/>')
            elif t["shape"] == "cylinder":
                g.append(f'<geom type="cylinder" pos="{t["x"]:.3f} {t["y"]:.3f} {1.5*r:.3f}" size="{r:.3f} {1.5*r:.3f}" rgba="{col}"/>')
            else:
                g.append(f'<geom type="sphere" pos="{t["x"]:.3f} {t["y"]:.3f} {r:.3f}" size="{r:.3f}" rgba="{col}"/>')
        li = rng.uniform(0.4, 0.9)
        lx, ly = rng.uniform(-1, 1, 2)
        # ロボット本体はカメラに写らないので、カメラだけの軽い体を使う（重いメッシュを毎回読み込まない）。
        # カメラの位置と向きは wrp8_full.xml の hp60c と同じ（腰軸の高さ 0.279m、前に 0.1415m、上に 0.0347m）
        return f"""<mujoco>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".65 .65 .65" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <light pos="{lx:.2f} {ly:.2f} 2.5" dir="0 0 -1" diffuse="{li:.2f} {li:.2f} {li:.2f}" castshadow="false"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>
    <body name="torso" pos="0 0 0.279">
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <camera name="hp60c" pos="0.1415 0 0.0347" xyaxes="0 -1 0 0 0 1" fovy="45.4"/>
    </body>
    {''.join(g)}
  </worldbody></mujoco>"""


# ------------------------------------------------------------ お手本（DWA）
def rollout(x, y, yaw, v, w, T=1.5, dt=0.1):
    pts = []
    for _ in range(int(T / dt)):
        yaw += w * dt
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        pts.append((x, y, yaw))
    return pts


def dwa(room, pose, vw, goal, prefer_v=0.2):
    """障害物をよけて goal（x, y）へ。goal が None なら「前へ」"""
    x, y, yaw = pose
    v0, w0 = vw
    best, best_s = (0.0, 0.0), -1e9
    for v in np.linspace(max(V_MIN, v0 - ACC_V * 0.3), min(V_MAX, v0 + ACC_V * 0.3), 7):
        for w in np.linspace(max(-W_MAX, w0 - ACC_W * 0.3), min(W_MAX, w0 + ACC_W * 0.3), 11):
            pts = rollout(x, y, yaw, v, w)
            P = np.array(pts)
            clr = float(room.clearance_v(P[:, 0], P[:, 1]).min())
            if clr < 0.03:
                continue
            ex, ey, eyaw = pts[-1]
            if goal is None:
                s = 1.5 * v * (1 if v > 0 else 3)            # とにかく前へ（後ろは嫌う）
            else:
                d = math.hypot(goal[0] - ex, goal[1] - ey)
                ang = abs(wrap(math.atan2(goal[1] - ey, goal[0] - ex) - eyaw))
                s = -2.0 * d - 0.6 * ang + 0.3 * v
            s += 0.4 * min(clr, 0.4) - 0.05 * abs(w)
            if s > best_s:
                best, best_s = (float(v), float(w)), s
    if best_s < -1e8:            # どこにも行けない → その場で左回り（詰まりからの脱出）
        best = (0.0, W_MAX * 0.8)
    return best


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def visible(pose, t):
    x, y, yaw = pose
    ang = wrap(math.atan2(t["y"] - y, t["x"] - x) - yaw)
    return abs(ang) < HFOV / 2 * 0.85, ang


# ------------------------------------------------------------ 1 エピソード
def make_task(rng, room):
    r = rng.random()
    if r < 0.6 and room.targets:
        t = room.targets[rng.integers(len(room.targets))]
        verb = rng.choice(["go to the", "move to the", "approach the", "drive to the"])
        return dict(kind="goto", target=t, text=f"{verb} {t['color']} {t['shape']}", T=40)
    if r < 0.72:
        return dict(kind="forward", text=str(rng.choice(["go forward", "move forward", "go straight avoiding obstacles"])), T=rng.uniform(4, 8))
    if r < 0.82:
        side = rng.choice(["left", "right"])
        return dict(kind="turn", side=side, text=f"turn {side}", T=rng.uniform(1.5, 3.5))
    if r < 0.9:
        return dict(kind="back", text=str(rng.choice(["move back", "go backward"])), T=rng.uniform(1.5, 3))
    return dict(kind="stop", text="stop", T=2.0)


def expert(task, room, pose, vw, t_now, state):
    if task["kind"] == "goto":
        tg = task["target"]
        d = math.hypot(tg["x"] - pose[0], tg["y"] - pose[1]) - tg["r"]
        if d < 0.40:                                  # 着いた → 止まる
            state["arrived"] = state.get("arrived", t_now)
            return (0.0, 0.0)
        vis, ang = visible(pose, tg)
        if not vis and not state.get("seen"):         # まだ見えない → 左に回って探す（いつも同じやり方）
            return (0.0, 0.7)
        state["seen"] = True
        # 立て直し中（少し下がる）
        if state.get("recover_until", -1) > t_now:
            return (-0.12, 0.0)
        # 部屋全体の道（A*）を作り、0.5m 先の点を目指す
        if "path" not in state or state.get("replan"):
            state["path"] = room.plan(pose[:2], (tg["x"], tg["y"]), tg["r"])
            state["replan"] = False
            state["best_d"], state["best_t"] = 1e9, t_now
        path = state["path"]
        if path:
            P = np.array(path)
            i = int(np.argmin(np.hypot(P[:, 0] - pose[0], P[:, 1] - pose[1])))
            j = min(i + 5, len(P) - 1)               # 0.5m 先
            wp = (P[j, 0], P[j, 1])
            remain = len(P) - i
        else:
            wp = (tg["x"], tg["y"])
            remain = d
        # 詰まり見張り：2.5 秒たっても道のりが縮まらない → 0.6 秒下がって道を作り直す
        if remain < state["best_d"] - 1:
            state["best_d"], state["best_t"] = remain, t_now
        elif t_now - state["best_t"] > 2.5:
            state["recover_until"] = t_now + 0.6
            state["replan"] = True
            state["best_t"] = t_now + 0.6
            state["recoveries"] = state.get("recoveries", 0) + 1
            return (-0.12, 0.0)
        return dwa(room, pose, vw, wp)
    if task["kind"] == "forward":
        return dwa(room, pose, vw, None)
    if task["kind"] == "turn":
        return (0.0, 0.8 if task["side"] == "left" else -0.8)
    if task["kind"] == "back":
        x, y, yaw = pose
        bx, by = x - 0.3 * math.cos(yaw), y - 0.3 * math.sin(yaw)
        return (-0.12, 0.0) if room.clearance(bx, by) > 0.05 else (0.0, 0.0)
    return (0.0, 0.0)


def limit(vw_prev, vw):
    dv = np.clip(vw[0] - vw_prev[0], -ACC_V * DT, ACC_V * DT)
    dw = np.clip(vw[1] - vw_prev[1], -ACC_W * DT, ACC_W * DT)
    return (vw_prev[0] + dv, vw_prev[1] + dw)


def depth_noise(rng, dep):
    """HP60C っぽく：0.2〜4m の外は 0（測れない）、距離に比例したノイズ、ところどころ穴"""
    d = dep.copy()
    d += rng.normal(0, 1, d.shape) * (0.002 + 0.004 * d ** 2)
    bad = (d < 0.2) | (d > 4.0) | (rng.random(d.shape) < 0.01)
    if rng.random() < 0.5:                       # 黒い物や斜めの面で抜ける感じの大きな穴
        cy, cx = rng.integers(0, d.shape[0]), rng.integers(0, d.shape[1])
        rr = rng.integers(3, 12)
        yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]
        bad |= (yy - cy) ** 2 + (xx - cx) ** 2 < rr ** 2
    out = np.round(d * 1000).astype(np.int32)
    out[bad] = 0
    return np.clip(out, 0, 65535).astype(np.uint16)


def run_episode(idx, rng, out_dir):
    room = Room(rng)
    m = mujoco.MjModel.from_xml_string(room.xml())
    m.mat_rgba[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")] = np.append(rng.uniform(0.5, 1.0, 3), 1)
    d = mujoco.MjData(m)
    # 描画は 1 つにまとめる（2 つあると GPU の切りかえが毎回 0.06 秒かかった）
    rgb_r = mujoco.Renderer(m, 240, 320)
    # ロボット自身の見た目（group 1、約 30 万ポリゴン）はカメラに写らないので描かない → 速くなる
    vopt = mujoco.MjvOption()
    vopt.geomgroup[1] = 0

    task = make_task(rng, room)
    # 開始の向き。15% は「壁や障害物の目の前」から（詰まりからの脱出のお手本）
    stuck_start = rng.random() < 0.15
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
    pose = [x, y, yaw]
    vw = (0.0, 0.0)
    noisy = rng.random() < 0.3                      # わざとふらつかせる回（お手本はきれいな値を記録）
    state, frames, depths, states, actions = {}, [], [], [], []
    pitch = 0.0
    n = int(task["T"] / DT)
    success, collided, stuck_t = False, False, 0
    hist = []
    for k in range(n):
        # --- カメラ画像（体はバランスでわずかに前後に揺れる）
        pitch = 0.9 * pitch + rng.normal(0, 0.01)
        d.qpos[0:3] = [pose[0], pose[1], BODY_Z]
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.array([0.0, CAM_PITCH0 + pitch, pose[2]]), "xyz")
        d.qpos[3:7] = q
        mujoco.mj_forward(m, d)
        rgb_r.update_scene(d, camera="hp60c", scene_option=vopt)
        frames.append(rgb_r.render().copy())
        rgb_r.enable_depth_rendering()
        rgb_r.update_scene(d, camera="hp60c", scene_option=vopt)
        dep = rgb_r.render()[::2, ::2].copy()          # 320×240 → 160×120
        rgb_r.disable_depth_rendering()
        depths.append(depth_noise(rng, dep))
        # --- お手本
        a = expert(task, room, pose, vw, k * DT, state)
        a = limit(vw, a)
        states.append(vw)
        actions.append(a)
        # --- 実際に動かす（ふらつく回は少しずれる）
        ex = (a[0] + rng.normal(0, 0.04), a[1] + rng.normal(0, 0.25)) if noisy else a
        ex = (float(np.clip(ex[0], V_MIN, V_MAX)), float(np.clip(ex[1], -W_MAX, W_MAX)))
        for _ in range(10):
            pose[2] = wrap(pose[2] + ex[1] * DT / 10)
            pose[0] += ex[0] * math.cos(pose[2]) * DT / 10
            pose[1] += ex[0] * math.sin(pose[2]) * DT / 10
        vw = a
        if room.clearance(pose[0], pose[1]) < -0.02:
            collided = True
            break
        # 詰まり（3 秒ほとんど動いていない、かつ着いていない）を数える
        hist.append((pose[0], pose[1]))
        if task["kind"] == "goto" and len(hist) > 30 and math.hypot(hist[-1][0] - hist[-30][0], hist[-1][1] - hist[-30][1]) < 0.05 \
                and "arrived" not in state and state.get("seen"):
            stuck_t += 1
        if "arrived" in state and k * DT - state["arrived"] > 1.0:
            success = True
            break
    if task["kind"] != "goto":
        success = not collided
    rgb_r.close()

    # --- 保存
    import imageio
    name = f"ep_{idx:05d}"
    imageio.mimsave(os.path.join(out_dir, name + "_rgb.mp4"), frames, fps=10, quality=7, macro_block_size=8)
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), depth=np.array(depths),
                        state=np.array(states, np.float32), action=np.array(actions, np.float32))
    meta = dict(episode=idx, text=task["text"], kind=task["kind"], frames=len(frames), success=bool(success),
                collided=bool(collided), stuck_start=bool(stuck_start), noisy=bool(noisy), stuck_steps=stuck_t,
                recoveries=state.get("recoveries", 0),
                room_L=room.L, n_obstacles=len(room.obstacles), n_targets=len(room.targets))
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", default="vla_data")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "episodes.jsonl"), "a", encoding="utf-8") as f:
        for i in range(a.start, a.start + a.episodes):
            rng = np.random.default_rng(a.seed * 100000 + i)
            meta = run_episode(i, rng, a.out)
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i:5d} {meta['kind']:8s} {meta['frames']:4d} コマ  成功 {meta['success']!s:5s} ぶつかり {meta['collided']!s:5s}  「{meta['text']}」", flush=True)


if __name__ == "__main__":
    main()
