#!/usr/bin/env python3
"""Jetson → ESP32 の走行指令（設計：ChatGPT 案 ／ 監督：Claude Code）

形（ESP32 の wrp8_esp32.ino と同じ、16 バイト）：
  AA 55 | 番号 uint8 | モード uint8（0=停止 1=バランス 2=走行）| v float32 LE | ω float32 LE
  | CRC16-CCITT-FALSE（0〜11 バイト、下位が先）| 0D 0A
921600bps 8N1、/dev/ttyTHS1（Jetson の 40 ピン 8=TX, 10=RX）

使い方：
  from wrp8_uart import WRP8Uart, MODE_DRIVE
  u = WRP8Uart(); u.set_cmd(0.1, 0.0, MODE_DRIVE) ... u.close()
試す：python3 wrp8_uart.py（w/s/a/d で動かす、スペースで止まる、q で終わる）
安全：set_cmd を 0.15 秒呼ばないと v=ω=0 を送る。ESP32 側も 0.2 秒受け取らないと 0 にする（二重）
"""
import struct
import sys
import threading
import time

PORT, BAUD = "/dev/ttyTHS1", 921600
SEND_HZ = 50.0
CMD_TIMEOUT = 0.15
MAX_V, MAX_W = 0.25, 1.0
MODE_STOP, MODE_BALANCE, MODE_DRIVE = 0, 1, 2


def crc16_ccitt_false(data: bytes) -> int:
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


assert crc16_ccitt_false(b"123456789") == 0x29B1     # 決まった検査値


def pack(seq: int, mode: int, v: float, w: float) -> bytes:
    body = struct.pack("<BBBBff", 0xAA, 0x55, seq & 0xFF, mode & 0xFF, v, w)
    return body + struct.pack("<H", crc16_ccitt_false(body)) + b"\r\n"


def clamp(x, lim):
    return max(-lim, min(lim, float(x)))


HALF_TRACK, WHEEL_CMD_LIM = 0.143, 0.28


def limit_wheels(v, w):
    """外側の車輪 |v| + 0.143|ω| ≤ 0.28 m/s（wrp8_env.limit_cmd と同じ。速い前進＋強い旋回で転ぶのを防ぐ）"""
    s = abs(v) + HALF_TRACK * abs(w)
    k = min(1.0, WHEEL_CMD_LIM / s) if s > 0 else 1.0
    return v * k, w * k


class WRP8Uart:
    def __init__(self, port=PORT, baud=BAUD, ser=None):
        if ser is None:
            import serial
            ser = serial.Serial(port, baud, timeout=0, write_timeout=0.05)
        self.ser = ser
        self.lock = threading.Lock()
        self.v = self.w = 0.0
        self.mode = MODE_BALANCE
        self.t_cmd = 0.0
        self.seq = 0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def set_cmd(self, v, w, mode=MODE_DRIVE):
        v, w = limit_wheels(clamp(v, MAX_V), clamp(w, MAX_W))
        with self.lock:
            self.v, self.w, self.mode = v, w, int(mode)
            self.t_cmd = time.monotonic()

    def stop(self):
        """その場でバランスだけ（車輪の指令 0）"""
        self.set_cmd(0.0, 0.0, MODE_BALANCE)

    def _send(self, mode, v, w):
        self.ser.write(pack(self.seq, mode, v, w))
        self.seq = (self.seq + 1) & 0xFF

    def _loop(self):
        period, nxt = 1.0 / SEND_HZ, time.monotonic()
        while self.running:
            with self.lock:
                mode, v, w = self.mode, self.v, self.w
                if time.monotonic() - self.t_cmd > CMD_TIMEOUT:     # 指令が古い → 0
                    v = w = 0.0
            try:
                self._send(mode, v, w)
            except Exception as e:                                 # 書けなくても止まらない（ESP32 側が 0.2 秒で止める）
                print("UART 送信失敗：", e, file=sys.stderr)
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))

    def close(self):
        self.running = False
        self.th.join(timeout=0.5)
        for _ in range(5):                                         # 終わるときはモード 0（モーター停止）
            try:
                self._send(MODE_STOP, 0.0, 0.0)
            except Exception:
                pass
            time.sleep(0.02)
        self.ser.close()


def _keyboard():
    import select
    import termios
    import tty
    u = WRP8Uart()
    keys = {"w": (0.15, 0.0), "s": (-0.15, 0.0), "a": (0.0, 0.8), "d": (0.0, -0.8), " ": (0.0, 0.0)}
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    print("w/s/a/d で動く、スペースで止まる、q で終わる（キーを押し続ける。離すと 0.15 秒で止まる）")
    try:
        while True:
            if select.select([sys.stdin], [], [], 0.05)[0]:
                k = sys.stdin.read(1)
                if k == "q":
                    break
                if k in keys:
                    u.set_cmd(*keys[k], MODE_DRIVE)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        u.close()


if __name__ == "__main__":
    _keyboard()
