"""WRP8 二輪脚ロボットの強化学習環境（Gymnasium）

観測（16 個）… 実機の ESP32 でも同じものが手に入るものだけ
  0-2  ジャイロ（IMU, rad/s）
  3-5  重力の向き（IMU から見た下向き。実機は加速度＋ジャイロのフィルタで出す）
  6-7  車輪の回転速度（エンコーダー, 無負荷回転数で割った値）
  8-9  サーボへの指令角（DS3240 は角度を返さないので「指令」を使う, 正規化）
  10-11 移動の指令（前後速度, 旋回速度）
  12-15 1 つ前の行動
行動（4 個, すべて -1〜1）
  0-1  左右の車輪の電圧（-1 = -12V, +1 = +12V）
  2-3  左右のもも角度 θ（-1 = 28°, 0 = 50°, +1 = 72°）
"""
import os
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
XMLS = {"full": os.path.join(_HERE, "wrp8_full.xml"),     # 全部品入り（tools/build_full.py で作る）
        "simple": os.path.join(_HERE, "wrp8.xml")}        # 棒だけの簡単なモデル
XML = XMLS["full"] if os.path.exists(XMLS["full"]) else XMLS["simple"]

# ---- 寸法（m）: src/design/fourbar.py と同じ ----
LU, LL, LK, LLK = 0.18803, 0.190, 0.193, 0.050
B = np.array([-0.06576, 0.06576])
WHEEL_R = 0.0325
# 速さの遅れをためる：VI_TAU 秒で忘れる。観測は ±3 まで（ためすぎ防止）。WRP8_VI_TAU で変えられる（実験用）
# full_drive5 は 2 秒で学習（忘れるのが速すぎて遅れが残った）→ full_drive6 から 20 秒。drive5 を試すときは WRP8_VI_TAU=2
VI_TAU = float(os.environ.get("WRP8_VI_TAU", "20.0"))
VI_SCALE = 0.2
TH0 = np.radians(50.0)              # モデルを置いた姿勢（ホーン中立 = サーボ 1500µs）。行動 0 もここ
TH_NOM = np.radians(57.0)           # 走るときの基本の姿勢（図 12）。ごほうびと開始姿勢はここが中心
TH_MIN, TH_MAX = np.radians(28.0), np.radians(72.0)
# ---- モーター（JGA25-371, 12V, 1:34）----
W_NL = 130.0 * 2 * np.pi / 60.0     # 無負荷 13.6 rad/s（12V のとき, ≒ 0.44 m/s）
# 電源：PD トリガー 20V → XL4015 ② → L298N → モーター。
# L298N はトランジスタで約 1.8〜3V 落ちる。XL4015 ② を 14V にして、モーターに約 12V かける
# （環境変数 WRP8_VMOTOR で変えられる。例：12 にすると L298N の後は 9〜10V）
V_SUPPLY = float(os.environ.get("WRP8_VMOTOR", "14.0"))
L298N_DROP = (1.8, 3.2)             # ST L298 データシート：1A で合計 1.80〜3.2V
# ---- サーボ（DS3240）----
SERVO_SPEED = 6.0                   # rad/s（DS3240：6.8V で 0.17s/60° = 6.2 rad/s。6V だと少し遅い）

PHYS_DT = 0.002


def fourbar(th):
    """θ（rad）→ ひざ K, Q, 車輪 W（ロボットの x, 上 の 2D, m）"""
    d = np.array([-np.sin(th), -np.cos(th)])
    K = LU * d
    v = B - K
    D = np.linalg.norm(v)
    a = (LLK**2 - LK**2 + D**2) / (2 * D)
    h = np.sqrt(max(LLK**2 - a**2, 0.0))
    u = v / D
    n = np.array([-u[1], u[0]])
    Q = K + a * u + h * n
    W = K - LL * (Q - K) / LLK
    return K, Q, W


def _ang(v):
    return np.arctan2(v[1], v[0])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


_K0, _Q0, _W0 = fourbar(TH0)
_PHI_SHIN0 = _ang(_Q0 - _K0)
_PHI_LINK0 = _ang(_Q0 - B)


def leg_qpos(th):
    """θ に合う (hip, knee, link) の qpos。MuJoCo の y 軸回転は 2D 角を -α 回す"""
    K, Q, W = fourbar(th)
    a_shin = -_wrap(_ang(Q - K) - _PHI_SHIN0)
    a_link = -_wrap(_ang(Q - B) - _PHI_LINK0)
    return th, a_shin - (th - TH0), a_link, W


HALF_TRACK = 0.143                  # 車輪の間隔の半分 m（モデルから）
WHEEL_CMD_LIM = 0.28                # 外側の車輪の速さの上限 m/s（最高速 0.44 の約 63%。残りはバランス用）


def limit_cmd(v, w):
    """外側の車輪の速さ |v| + 0.143|ω| が 0.28 m/s を超える指令は、v と ω を同じ割合で小さくする。
    速い前進と強い旋回を同時に出すと車輪が最高速に近づき、バランスの余裕がなくなって転んだ（robust_test）。
    Jetson（wrp8_uart.py）と ESP32 でも同じ制限をかける"""
    s = abs(v) + HALF_TRACK * abs(w)
    k = min(1.0, WHEEL_CMD_LIM / s) if s > 0 else 1.0
    return np.array([v * k, w * k])


def load_policy(run):
    """保存した AI を読む。入力 16 個（前の AI）でも 17 個（速さの遅れ入り）でも使える。
    17 個目は最後に足してあるので、16 個の AI には観測の前 16 個だけを渡す。  act = pol(obs)"""
    import pickle
    from stable_baselines3 import PPO
    model = PPO.load(run + ".zip", device="cpu")
    with open(run + "_vecnorm.pkl", "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    n = norm.obs_rms.mean.shape[0]

    def pol(obs):
        a, _ = model.predict(norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :n]), deterministic=True)
        return a[0]
    pol.n, pol.model, pol.norm = n, model, norm
    return pol


class WRP8Env(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, task="drive", randomize=True, ctrl_hz=100, episode_s=20.0,
                 pushes=True, render_mode=None, seed=None, model=None, fix_hip=True, vint=True):
        super().__init__()
        # vint：観測の 17 個目に「速さの遅れをためた値」を入れる（ない AI は重心がずれると指令の速さに届かない）
        self.vint = vint
        self.v_int = 0.0
        # fix_hip=True：脚（もも角度）は 57° に固定して、AI は車輪だけ動かす。
        # AI に脚も動かさせると、脚を急にたたむ反動で後ろに倒れることがわかった（13/30 → 固定で 18/30）
        self.fix_hip = fix_hip
        xml = XMLS[model] if model else XML
        self.task = task
        self.randomize = randomize
        self.pushes = pushes
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.decim = int(round(1.0 / ctrl_hz / PHYS_DT))
        self.max_steps = int(episode_s * ctrl_hz)
        self.ctrl_dt = self.decim * PHYS_DT
        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qa = {n: m.jnt_qposadr[jid(n)] for n in
                   ["hip_l", "knee_l", "link_l", "motor_l", "backlash_l",
                    "hip_r", "knee_r", "link_r", "motor_r", "backlash_r"]}
        self.va = {n: m.jnt_dofadr[jid(n)] for n in ["motor_l", "motor_r", "hip_l", "hip_r"]}
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.g_torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "torso")
        self.g_floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.g_wheels = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["wheel_l", "wheel_r"]]
        self.a_hip = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ["hip_l", "hip_r"]]
        self.a_whl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ["wheel_l", "wheel_r"]]
        # ランダム化の元の値
        self._mass0 = m.body_mass.copy()
        self._inert0 = m.body_inertia.copy()
        self._ipos0 = m.body_ipos.copy()
        self._fric0 = m.geom_friction.copy()
        self._kspr0 = m.tendon_stiffness.copy()
        self._gain0 = m.actuator_gainprm.copy()
        self._bias0 = m.actuator_biasprm.copy()

        self.observation_space = spaces.Box(-np.inf, np.inf, (17 if vint else 16,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self._renderer = None
        self.push_f = np.zeros(3)
        self.cmd_scale = 1.0
        self.init_pitch = 0.05          # 開始時の「つり合いの傾き」からのばらつき（rad、約 3°。手で支えて放すくらい）
        self.b_wheels = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ["wheel_l", "wheel_r"]]
        self.pitch_eq = 0.0

    # ------------------------------------------------------------
    def _randomize(self):
        m, r = self.model, self.np_random
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inert0
        m.body_ipos[:] = self._ipos0
        m.geom_friction[:] = self._fric0
        m.tendon_stiffness[:] = self._kspr0
        m.actuator_gainprm[:] = self._gain0
        m.actuator_biasprm[:] = self._bias0
        self.motor_k = np.ones(2)
        self.vfac = (V_SUPPLY - np.mean(L298N_DROP)) / 12.0   # モーターに届く電圧 / 12V
        self.delay_steps = 10                       # 20 ms
        self.gyro_bias = np.zeros(3)
        if not self.randomize:
            return
        s = r.uniform(0.8, 1.2, size=m.nbody)      # 質量 ±20%
        s[0] = 1.0
        m.body_mass[:] = self._mass0 * s
        m.body_inertia[:] = self._inert0 * s[:, None]
        m.body_ipos[self.torso] = self._ipos0[self.torso] + r.uniform([-0.015, -0.01, -0.015], [0.015, 0.01, 0.025])
        mu = r.uniform(0.4, 1.2)                    # 床の摩擦
        for g in self.g_wheels:
            m.geom_friction[g, 0] = mu
        m.tendon_stiffness[:] = self._kspr0 * r.uniform(0.9, 1.1)
        kp = r.uniform(0.7, 1.3)
        for a in self.a_hip:
            m.actuator_gainprm[a, 0] = self._gain0[a, 0] * kp
            m.actuator_biasprm[a, 1] = self._bias0[a, 1] * kp
        self.motor_k = r.uniform(0.85, 1.15) * r.uniform(0.95, 1.05, size=2)   # モーターの個体差・左右差
        self.vfac = (V_SUPPLY * r.uniform(0.97, 1.03) - r.uniform(*L298N_DROP)) / 12.0
        self.delay_steps = int(r.integers(5, 16))   # 遅れ 10〜30 ms
        self.gyro_bias = r.normal(0, 0.01, size=3)

    def set_cmd_scale(self, s):
        """学習の進み具合に合わせて、指令の大きさを 0〜1 で変える（train.py が呼ぶ）"""
        self.cmd_scale = float(np.clip(s, 0.0, 1.0))

    def _new_cmd(self):
        """新しい目標の指令。実際に AI に渡す self.cmd は、ここへ少しずつ近づく（_ramp_cmd）"""
        r = self.np_random
        if self.task == "balance" or r.random() < 0.2:
            self.cmd_goal = np.zeros(2)
        else:
            # 前後 0.25、旋回 1.0。cmd_scale で小さい指令から慣らす
            self.cmd_goal = np.array([r.uniform(-0.25, 0.25), r.uniform(-1.0, 1.0)]) * self.cmd_scale
            if r.random() < 0.3:
                self.cmd_goal[1] = 0.0
            self.cmd_goal = limit_cmd(*self.cmd_goal)

    def _ramp_cmd(self):
        """指令の急な変化を防ぐ：速さ 0.5 m/s²、旋回 3 rad/s² まで（ESP32 でも同じ制限をかける）"""
        lim = np.array([0.5, 3.0]) * self.ctrl_dt
        self.cmd = self.cmd + np.clip(self.cmd_goal - self.cmd, -lim, lim)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._randomize()
        m, d, r = self.model, self.data, self.np_random
        mujoco.mj_resetData(m, d)
        # 開始のもも角度は 57°±5°（実機でも手で 57° 付近に支えてから放す）
        spread = 0.03 if self.fix_hip else 0.09
        th = np.clip(TH_NOM + r.uniform(-spread, spread) * (1 if self.randomize else 0), TH_MIN + 0.05, TH_MAX - 0.05)
        h, k, l, W = leg_qpos(th)
        for side in ("l", "r"):
            d.qpos[self.qa["hip_" + side]] = h
            d.qpos[self.qa["knee_" + side]] = k
            d.qpos[self.qa["link_" + side]] = l

        def place(p):
            z = -W[0] * np.sin(p) + W[1] * np.cos(p)
            d.qpos[0:3] = [0.0, 0.0, WHEEL_R - z + 0.002]
            d.qpos[3:7] = [np.cos(p / 2), 0.0, np.sin(p / 2), 0.0]
            mujoco.mj_forward(m, d)
            wx = 0.5 * (d.xpos[self.b_wheels[0], 0] + d.xpos[self.b_wheels[1], 0])
            return d.subtree_com[self.torso, 0] - wx       # 重心が車輪より前なら +

        # 釣り合いの傾き（重心が車輪の真上にくる傾き）を探す。重心は腰軸より後ろなので少し前に傾く。
        # 以前は「まっすぐ」から始めていて、毎回つり合いから数度ずれていた → 開始直後に半分転んでいた
        lo, hi = -0.5, 0.5
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if place(mid) > 0:
                hi = mid
            else:
                lo = mid
        self.pitch_eq = 0.5 * (lo + hi)
        pitch = self.pitch_eq + (r.uniform(-self.init_pitch, self.init_pitch) if self.randomize else 0.0)
        place(pitch)
        self.servo_cmd = np.array([th, th])
        d.ctrl[self.a_hip] = self.servo_cmd
        mujoco.mj_forward(m, d)
        self.last_act = np.zeros(4)
        self.act_hist = deque([np.zeros(4)] * 16, maxlen=16)
        self.steps = 0
        self.push_t = r.uniform(2.0, 5.0)
        self.push_left = 0
        self.cmd = np.zeros(2)                 # 止まった状態から始める
        self.v_int = 0.0
        self.ep_track, self.ep_n = 0.0, 0
        self._new_cmd()
        return self._obs(), {}

    # ------------------------------------------------------------
    def _R(self):
        return self.data.xmat[self.torso].reshape(3, 3)

    def _obs(self):
        d, r = self.data, self.np_random
        R = self._R()
        gyro = d.sensor("gyro").data.copy() + self.gyro_bias
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        wv = np.array([d.qvel[self.va["motor_l"]], d.qvel[self.va["motor_r"]]]) / W_NL
        hip = (self.servo_cmd - TH0) / (TH_MAX - TH0)
        if self.randomize:
            gyro += r.normal(0, 0.02, 3)
            grav += r.normal(0, 0.02, 3)
            wv += r.normal(0, 0.01, 2)
        cmd = self.cmd / np.array([0.35, 1.5])   # 倍率は学習済み AI と合わせるため変えない
        o = [gyro, grav, wv, hip, cmd, self.last_act]
        if self.vint:
            o.append([np.clip(self.v_int / VI_SCALE, -3.0, 3.0)])
        return np.concatenate(o).astype(np.float32)

    def _update_vint(self):
        """車輪の回転から速さを出し、指令との差を「少しずつ忘れながら」ためる（ESP32 でも同じ式）"""
        d = self.data
        v_wheel = WHEEL_R * 0.5 * (d.qvel[self.va["motor_l"]] + d.qvel[self.va["motor_r"]])
        if self.randomize:
            v_wheel += self.np_random.normal(0, 0.01 * W_NL * WHEEL_R)
        self.v_int += self.ctrl_dt * ((v_wheel - self.cmd[0]) - self.v_int / VI_TAU)
        self.v_int = float(np.clip(self.v_int, -3 * VI_SCALE, 3 * VI_SCALE))   # 観測の上限と同じところで止める

    def _apply(self, act):
        """1 物理ステップ分：サーボの速度制限と、モーターの電圧→トルク"""
        d = self.data
        target = np.full(2, TH_NOM) if self.fix_hip else TH0 + act[2:4] * (TH_MAX - TH0)
        step = SERVO_SPEED * PHYS_DT
        self.servo_cmd = self.servo_cmd + np.clip(target - self.servo_cmd, -step, step)
        d.ctrl[self.a_hip] = self.servo_cmd
        w = np.array([d.qvel[self.va["motor_l"]], d.qvel[self.va["motor_r"]]])
        # 直流モーター：トルク ∝（かけた電圧 − 回転による逆起電力）。12V 停動トルクを 1 とした値
        tq = self.motor_k * (self.vfac * act[0:2] - w / W_NL)
        lim = self.motor_k * self.vfac
        d.ctrl[self.a_whl] = np.clip(tq, -lim, lim)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        m, d, r = self.model, self.data, self.np_random
        # 押し（外乱）
        if self.pushes and self.randomize:
            t = self.steps * self.ctrl_dt
            if t >= self.push_t:
                self.push_t = t + r.uniform(2.0, 5.0)
                self.push_left = 10
                ang = r.uniform(0, 2 * np.pi)
                # 0.1 秒の押し。15N だと 3.7kg が 0.4 m/s 動き、車輪の最高速 0.44 m/s で追いつけない。
                # 指で軽く押すくらい（2〜8N, 最大 0.2 m/s）にする
                self.push_f = r.uniform(2, 8) * np.array([np.cos(ang), np.sin(ang), 0.0])
            d.xfrc_applied[self.torso, :3] = self.push_f if self.push_left > 0 else 0.0
            self.push_left -= 1
        for _ in range(self.decim):
            self.act_hist.append(a)
            self._apply(self.act_hist[-1 - self.delay_steps])
            mujoco.mj_step(m, d)
        self.steps += 1
        if self.steps % int(5.0 / self.ctrl_dt) == 0:
            self._new_cmd()
        self._ramp_cmd()
        self._update_vint()

        R = self._R()
        up = R[2, 2]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        v = d.qvel[0:3]
        vx = np.cos(yaw) * v[0] + np.sin(yaw) * v[1]
        wz = (R @ d.qvel[3:6])[2]
        th = np.array([d.qpos[self.qa["hip_l"]], d.qpos[self.qa["hip_r"]]])

        fell = up < np.cos(0.8) or d.qpos[2] < 0.10 or self._torso_hits_floor()
        # 指令についていくごほうび。幅を細く（0.05 m/s, 0.2 rad/s）して、小さい指令を無視すると
        # はっきり損になるようにする（幅が広いと「止まっているだけ」でもほぼ満点になってしまった）
        self.track_v = np.exp(-((vx - self.cmd[0]) / 0.05) ** 2)
        self.track_w = np.exp(-((wz - self.cmd[1]) / 0.2) ** 2)
        # 幅の広い項：細い項だけだと 0.1 m/s ずれたときごほうびがほぼ 0 で、どちらに直せばよいか分からない
        track_v_wide = np.exp(-((vx - self.cmd[0]) / 0.15) ** 2)
        rew = (1.0
               + 2.0 * self.track_v
               + 1.0 * track_v_wide
               + 1.0 * self.track_w
               - 2.0 * (1.0 - up)
               - 5.0 * (th[0] - th[1]) ** 2
               - 1.0 * np.sum((th - TH_NOM) ** 2)         # もも角度は 57° 付近に（急に脚を伸ばさない）
               - 0.1 * np.sum((a - self.last_act) ** 2)   # 急な動きをきらう
               - 0.005 * np.sum(a[0:2] ** 2))
        if fell:
            rew -= 5.0
        self.last_act = a
        trunc = self.steps >= self.max_steps
        self.ep_track += 0.5 * (self.track_v + self.track_w)
        self.ep_n += 1
        info = {"vx": vx, "wz": wz, "wheel_sat": float(np.max(np.abs(d.qvel[[self.va["motor_l"], self.va["motor_r"]]])) / W_NL),
                "track": self.ep_track / self.ep_n}          # 1 回の挑戦での「指令についていけた度」0〜1
        return self._obs(), float(rew), bool(fell), bool(trunc), info

    def _torso_hits_floor(self):
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {self.g_torso, self.g_floor}:
                return True
        return False

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="track")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
