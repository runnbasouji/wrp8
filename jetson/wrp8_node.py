#!/usr/bin/env python3
"""Jetson のまとめ役（ROS2 ノード）：HP60C の深度 → 安全装置 → ESP32

  指令の出どころ（VLA・キー操作など）── /wrp8/cmd（geometry_msgs/Twist：linear.x = v、angular.z = ω）
        │
        ▼  Supervisor（ROS なしでも動く心臓部）
     ・指令が 0.3 秒来なければ v=ω=0（VLA が固まっても止まる）
     ・深度が 0.5 秒来なければ前進しない（カメラが止まっても突っ込まない）
     ・safety.DepthSafety で近い物を見て減速・停止
        │
        ▼  wrp8_uart.WRP8Uart（50Hz、車輪の制限、0.15 秒で 0、ESP32 側も 0.2 秒で 0）
      ESP32

動かし方（Jetson、ROS2 Humble）：
  python3 wrp8_node.py --ros-args -p depth_topic:=/camera/depth/image_raw -p info_topic:=/camera/depth/camera_info
  トピック名は `ros2 topic list` で確かめる（HP60C のドライバで名前がちがう。前に RViz で表示できたときの名前を使う）
試す（ROS なし、Windows でも）：python wrp8_node.py --selftest
"""
import sys
import time

import numpy as np

from safety import DepthSafety, SafetyConfig
from wrp8_uart import MODE_BALANCE, MODE_DRIVE

CMD_TIMEOUT = 0.3
DEPTH_TIMEOUT = 0.5
DEPTH_STRIDE = 4          # 640×480 → 160×120（シミュの深度と同じ細かさ。計算が軽い）


class Supervisor:
    """ROS に頼らない心臓部。時刻は外から渡す（テストしやすいように）"""

    def __init__(self, uart, cfg: SafetyConfig = None):
        self.uart = uart
        self.safety = DepthSafety(cfg)
        self.cmd = (0.0, 0.0)
        self.t_cmd = -1e9
        self.depth = None
        self.t_depth = -1e9
        self.status = "起動"

    def on_cmd(self, v, w, now):
        self.cmd, self.t_cmd = (float(v), float(w)), now

    def on_depth(self, depth_mm, now):
        self.depth, self.t_depth = depth_mm[::DEPTH_STRIDE, ::DEPTH_STRIDE], now

    def on_camera_info(self, height, fy):
        """カメラ情報から縦の画角を出して、安全装置に入れる（間引いても画角は同じ）"""
        fovy = float(np.degrees(2 * np.arctan(height / 2 / fy)))
        if abs(fovy - self.safety.cfg.fovy_deg) > 0.5:
            self.safety.cfg.fovy_deg = fovy
            self.safety._rays = None

    def tick(self, now):
        """20Hz で呼ぶ。ESP32 に送る (v, ω, モード) を決める"""
        v, w = self.cmd
        if now - self.t_cmd > CMD_TIMEOUT:
            v, w, self.status = 0.0, 0.0, "指令なし → その場で立つ"
        elif self.depth is None or now - self.t_depth > DEPTH_TIMEOUT:
            v = float(np.clip(v, -self.safety.cfg.v_back, 0.0))     # 前進しない。後退は 0.10 まで
            w = float(np.clip(w, -1.0, 1.0))
            self.status = "深度が来ない → 前進しない"
        else:
            v, w, self.status = self.safety.filter(v, w, self.depth)
        mode = MODE_DRIVE if (v != 0.0 or w != 0.0) else MODE_BALANCE
        self.uart.set_cmd(v, w, mode)
        return v, w, mode


def ros_main():
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from wrp8_uart import WRP8Uart

    class WRP8Node(Node):
        def __init__(self):
            super().__init__("wrp8_supervisor")
            p = self.declare_parameter
            # 初期値は ascamera ドライバ（Gemini 調べ・要確認）。ros2 topic list で確かめて -p で直す
            depth_topic = p("depth_topic", "/ascamera_hp60c/camera_publisher/depth0/image_raw").value
            info_topic = p("info_topic", "/ascamera_hp60c/camera_publisher/depth0/camera_info").value
            port = p("port", "/dev/ttyTHS1").value
            cfg = SafetyConfig(cam_h=p("cam_h", 0.26).value)    # モデルでは 0.257m。実機で測って -p cam_h:=…
            self.uart = WRP8Uart(port=port)
            self.sup = Supervisor(self.uart, cfg)
            self.create_subscription(Twist, "/wrp8/cmd", self.cb_cmd, 10)
            self.create_subscription(Image, depth_topic, self.cb_depth, 2)
            self.create_subscription(CameraInfo, info_topic, self.cb_info, 2)
            self.pub = self.create_publisher(String, "/wrp8/status", 10)
            self.create_timer(0.05, self.cb_timer)
            self.get_logger().info(f"深度 {depth_topic}、UART {port}")

        def now(self):
            return time.monotonic()

        def cb_cmd(self, m):
            self.sup.on_cmd(m.linear.x, m.angular.z, self.now())

        def cb_depth(self, m):
            e = ">" if m.is_bigendian else "<"
            if m.encoding in ("16UC1", "mono16"):              # mm
                d = np.frombuffer(m.data, dtype=e + "u2").reshape(m.height, m.step // 2)[:, :m.width]
            elif m.encoding == "32FC1":                        # m（ドライバの設定によってはこちら）
                f = np.frombuffer(m.data, dtype=e + "f4").reshape(m.height, m.step // 4)[:, :m.width]
                d = np.nan_to_num(f * 1000.0, nan=0.0, posinf=0.0).clip(0, 65535).astype(np.uint16)
            else:
                self.get_logger().warn(f"深度の形がちがう：{m.encoding}", throttle_duration_sec=5)
                return
            self.sup.on_depth(d, self.now())

        def cb_info(self, m):
            if m.k[4] > 0:
                self.sup.on_camera_info(m.height, m.k[4])

        def cb_timer(self):
            v, w, mode = self.sup.tick(self.now())
            self.pub.publish(String(data=f"v={v:+.2f} w={w:+.2f} mode={mode} {self.sup.status}"))

    rclpy.init()
    node = WRP8Node()
    try:
        rclpy.spin(node)
    finally:
        node.uart.close()
        node.destroy_node()
        rclpy.shutdown()


def selftest():
    from safety import _synthetic

    class FakeUart:
        def set_cmd(self, v, w, mode):
            self.last = (v, w, mode)

    cfg = SafetyConfig()
    big = lambda box: np.kron(_synthetic(cfg, box=box), np.ones((DEPTH_STRIDE, DEPTH_STRIDE), np.uint16))  # 640×480 にする
    u = FakeUart()
    s = Supervisor(u, SafetyConfig())
    s.on_camera_info(480, 573.6)                  # 実機の HP60C の fy
    ok = True

    def check(name, got, want):
        nonlocal ok
        good = all(abs(a - b) < 0.02 for a, b in zip(got, want))
        ok &= good
        print(f"{'OK ' if good else 'NG '} {name:28s} → v {got[0]:+.3f} w {got[1]:+.2f} mode {got[2]}  ({s.status})")

    t = 100.0
    check("指令も深度もまだ", s.tick(t), (0, 0, MODE_BALANCE))
    s.on_cmd(0.2, 0.0, t)
    check("指令あり・深度なし", s.tick(t), (0, 0, MODE_BALANCE))
    s.on_depth(big(None), t)
    check("何もない", s.tick(t), (0.2, 0, MODE_DRIVE))
    s.on_depth(big((0.5, 0.0, 0.3, 0.3)), t)
    check("正面 0.5m に箱", s.tick(t), (0.1875, 0, MODE_DRIVE))
    s.on_depth(big((0.205, 0.0, 0.3, 0.3)), t)
    check("正面 0.205m に箱 → 止まる", s.tick(t), (0, 0, MODE_BALANCE))
    s.on_cmd(0.0, 0.8, t)
    check("箱の前でその場旋回はできる", s.tick(t), (0, 0.8, MODE_DRIVE))
    s.on_depth(big(None), t)
    s.on_cmd(0.2, 0.0, t + 0.6)                     # 指令は新しい、深度だけ古い
    check("深度が 0.6 秒古い → 前進しない", s.tick(t + 0.6), (0, 0, MODE_BALANCE))
    assert "深度" in s.status
    s.on_cmd(-0.2, 0.0, t + 0.6)
    check("深度が古くても後退は 0.10 まで", s.tick(t + 0.6), (-0.1, 0, MODE_DRIVE))
    s.on_depth(big(None), t + 1.0)
    check("指令が 0.4 秒古い", s.tick(t + 1.0), (0, 0, MODE_BALANCE))
    assert "指令" in s.status
    print("全部 OK" if ok else "NG あり")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        ros_main()
