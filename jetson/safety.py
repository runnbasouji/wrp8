#!/usr/bin/env python3
"""Jetson の安全装置：深度画像だけで判断して、VLA の指令 (v, ω) を「安全な範囲」に直す

VLA が間違えても、ここで止まる（VLA → safety → wrp8_uart → ESP32）。
  ・進む道（ロボットの幅＋余裕）の中にある一番近い物の距離 d を出す
  ・d が 0.30m 以下なら前進 0、0.80m までは速さを比例で落とす
  ・道の中の深度が読めない（穴が多い）ときは、ゆっくり（0.05 m/s）
  ・後ろにはカメラがないので、後退は 0.10 m/s まで
  ・その場旋回はそのまま許す（車体の幅の中で回るので）。前進しながら曲がるときは、曲がる側に道をずらして調べる
数値はシミュと実機で決め直す（推測の初期値）。numpy だけで動く。

カメラ：HP60C（深度 = 光軸方向の距離 mm、0 = 測れない）。体の座標：x 前、y 左、z 上。
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SafetyConfig:
    fovy_deg: float = 45.4         # 縦の画角（実機の HP60C：fy 573.6・480 行 → 45.4°。wrp8_node はカメラ情報で上書き）
    cam_h: float = 0.26            # カメラの床からの高さ m（全部品モデルでつり合いの姿勢 0.257m。実機で測る）
    cam_pitch_deg: float = 8.0     # カメラが下を向いている角度（体がつり合いで前に約 8° 傾く）
    half_width: float = 0.16       # ロボットの半分の幅（車輪 ±0.143m の外側まで）＋ 余裕をこの下で足す
    margin: float = 0.03           # 0.16+0.03 ≒ お手本（datagen）がよけるときの半径 0.20m と同じにする
    z_min: float = 0.04            # 床から 4cm より低いものは床とみなす（段差は見ない）
    z_max: float = 0.70            # 頭より高いものは見ない
    # 距離は「カメラから」。カメラはロボットの中心より 0.14m 前。0.30m だとお手本の「着いた」（中心から 0.40m）より手前で
    # 必ず止まってしまった。0.20m = HP60C が測れる一番近い距離（止まるのに要る 0.11m＋体の前のはみ出しも間に合う）
    d_stop: float = 0.20
    d_slow: float = 0.60
    v_max: float = 0.25
    v_back: float = 0.10
    v_blind: float = 0.05          # 道が見えないときの上限
    min_valid: float = 0.4         # 道の中で測れた点の割合がこれより少なければ「見えない」
    lookahead: float = 1.0         # 曲がるとき、この時間（秒）ぶん先の向きに道をずらす


class DepthSafety:
    def __init__(self, cfg: SafetyConfig = None):
        self.cfg = cfg if cfg is not None else SafetyConfig()   # set_pitch で書き換えるので共有しない
        self._rays = None

    def _prepare(self, h, w):
        """画素ごとの「光軸距離 1 あたりの体の座標」を先に計算しておく"""
        c = self.cfg
        f = (h / 2) / np.tan(np.radians(c.fovy_deg) / 2)
        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        # カメラ座標（前、左、上）で光軸距離 1 のときの点
        fwd, left, up = np.ones_like(u), -u / f, -v / f
        p = np.radians(c.cam_pitch_deg)              # 下向きに p 回す
        x = fwd * np.cos(p) + up * np.sin(p)
        z = -fwd * np.sin(p) + up * np.cos(p)
        self._rays = (x, left, z)
        self._shape = (h, w)

    def set_pitch(self, pitch_deg):
        """体の傾きでカメラが上下に振れると、床を「物」とまちがえる（Gemini 指摘）。
        ESP32 から傾きが届いたら呼ぶ（0.5° 以上変わったときだけ計算し直す）"""
        if abs(pitch_deg - self.cfg.cam_pitch_deg) > 0.5:
            self.cfg.cam_pitch_deg = float(pitch_deg)
            self._rays = None

    def nearest(self, depth_mm, w_cmd=0.0, v_cmd=0.0):
        """進む道の中で一番近い物までの前向きの距離 m と、道の中で測れた点の割合"""
        c = self.cfg
        if self._rays is None or self._shape != depth_mm.shape:
            self._prepare(*depth_mm.shape)
        rx, ry, rz = self._rays
        d = depth_mm.astype(np.float32) / 1000.0
        valid = d > 0.05
        X, Y, Z = rx * d, ry * d, c.cam_h + rz * d
        # 曲がりながら進むときは、少し先の向き（ω×時間）に道を回す
        yaw = np.clip(w_cmd * c.lookahead, -0.8, 0.8) if v_cmd > 0 else 0.0
        Xr = X * np.cos(yaw) + Y * np.sin(yaw)
        Yr = -X * np.sin(yaw) + Y * np.cos(yaw)
        in_lane = (np.abs(Yr) < c.half_width + c.margin) & (Xr > 0.05) & (Xr < 3.0)
        # 道の中に入るはずの画素（床が見えるはずの所も含む）で、測れた割合を見る
        lane_px = (np.abs(ry / np.maximum(rx, 1e-3)) < 0.5) & (rz < 0)
        seen = valid[lane_px].mean() if lane_px.any() else 0.0
        obst = valid & in_lane & (Z > c.z_min) & (Z < c.z_max)
        dist = float(Xr[obst].min()) if obst.any() else np.inf
        return dist, float(seen)

    def filter(self, v, w, depth_mm):
        """VLA の (v, ω) → 安全な (v, ω) と、理由の文字列"""
        c = self.cfg
        v = float(np.clip(v, -c.v_back, c.v_max))
        w = float(np.clip(w, -1.0, 1.0))
        if v <= 0:
            return v, w, "後退かその場（後ろは見えないので後退は 0.10 まで）"
        dist, seen = self.nearest(depth_mm, w, v)
        lim = c.v_max * np.clip((dist - c.d_stop) / (c.d_slow - c.d_stop), 0.0, 1.0)
        if lim < 0.02:                     # 這うように近づき続けない：ほぼ 0 なら止める
            lim = 0.0
        why = f"前の物まで {dist:.2f}m"
        if seen < c.min_valid:
            lim = min(lim, c.v_blind)
            why += f"、道が見えにくい（{seen:.0%}）"
        return min(v, lim), w, why


# ---------------------------------------------------------------- 自己テスト（作った深度画像で）
def _synthetic(cfg, h=120, w=160, box=None, holes=0.0, seed=0):
    """床と箱だけの部屋の深度画像（mm）を作る。box = (前の距離, 左の位置, 幅, 高さ)"""
    s = DepthSafety(cfg)
    s._prepare(h, w)
    rx, ry, rz = s._rays
    t = np.full((h, w), np.inf)
    floor = rz < 0
    t[floor] = cfg.cam_h / -rz[floor]                 # 床 z=0 にあたる光軸距離
    if box:
        bx, by, bw, bh = box
        tb = bx / np.maximum(rx, 1e-6)                # 前の面 x=bx にあたる
        Yb, Zb = ry * tb, cfg.cam_h + rz * tb
        hit = (np.abs(Yb - by) < bw / 2) & (Zb > 0) & (Zb < bh) & (tb < t)
        t[hit] = tb[hit]
    t[~np.isfinite(t) | (t > 4.0)] = 0                # 4m より遠い・空 = 測れない
    if holes:
        t[np.random.default_rng(seed).random((h, w)) < holes] = 0
    return (t * 1000).astype(np.uint16)


if __name__ == "__main__":
    cfg = SafetyConfig()
    s = DepthSafety(cfg)
    cases = [("何もない", None, 0.0, 0.2, 0.0, 0.2),
             ("正面 0.5m に箱", (0.5, 0.0, 0.3, 0.3), 0.0, 0.2, 0.0, 0.1875),
             ("正面 0.21m に箱", (0.21, 0.0, 0.3, 0.3), 0.0, 0.2, 0.0, 0.0),
             ("横 0.5m にずれた箱（道の外）", (0.6, 0.5, 0.2, 0.3), 0.0, 0.2, 0.0, 0.2),
             # 実機の横の画角は 58°（左右 29°）なので、画面の中（左 29° より内側）に入る箱で試す。
             # まっすぐなら道の外、左に曲がると道の中になる位置
             ("左に曲がる先に箱", (0.5, 0.27, 0.14, 0.3), 0.0, 0.25, 0.8, None),
             ("同じ箱でまっすぐ（道の外）", (0.5, 0.27, 0.14, 0.3), 0.0, 0.2, 0.0, 0.2),
             ("穴だらけ（見えない）", None, 0.8, 0.2, 0.0, 0.05),
             ("後退", (0.21, 0.0, 0.3, 0.3), 0.0, -0.2, 0.0, -0.1)]
    ok = True
    for name, box, holes, v, w, want in cases:
        dm = _synthetic(cfg, box=box, holes=holes)
        v2, w2, why = s.filter(v, w, dm)
        good = (want is None and v2 < v) or (want is not None and abs(v2 - want) < 0.02)
        ok &= good
        print(f"{'OK ' if good else 'NG '} {name:16s} v {v:+.2f} → {v2:+.3f}  ({why})")
    # 体が 4° 余分に前に傾いたとき：傾きを知らないと床を物とまちがえる → set_pitch で直る
    dm = _synthetic(SafetyConfig(cam_pitch_deg=12.0))
    wrong = DepthSafety(SafetyConfig()).nearest(dm, 0, 0.2)[0]
    s2 = DepthSafety(SafetyConfig())
    s2.set_pitch(12.0)
    right = s2.nearest(dm, 0, 0.2)[0]
    good = np.isinf(right)
    ok &= good
    print(f"{'OK ' if good else 'NG '} 傾き 12° の画像：傾きを知らない {wrong:.2f}m（まちがい）→ set_pitch 後 {right:.2f}m")
    print("全部 OK" if ok else "NG あり")
