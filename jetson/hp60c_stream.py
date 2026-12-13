#!/usr/bin/env python3
"""HP60C の RGB と深度を横に並べて、ブラウザで見られる動画（MJPEG）として配信する
  python3 hp60c_stream.py            → Jetson の 127.0.0.1:8090（PC からは SSH トンネルで見る）
  ブラウザで http://127.0.0.1:8090/ を開く
深度の色はシミュの VLA と同じ考え方：0.2〜4m、近いほど明るい、黒は測れない所。真ん中の距離と測れた割合も書く
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

NS = "/ascamera_hp60c/camera_publisher"
PORT = 8090
lock = threading.Lock()
latest = {"rgb": None, "depth": None, "jpg": None, "t": 0.0, "fps": 0.0}


class Sub(Node):
    def __init__(self):
        super().__init__("wrp8_stream")
        self.create_subscription(Image, NS + "/rgb0/image", self.cb_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, NS + "/depth0/image_raw", self.cb_depth, qos_profile_sensor_data)
        self.n, self.t0 = 0, time.time()

    def cb_rgb(self, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        with lock:
            latest["rgb"] = a if m.encoding.lower().startswith("bgr") else a[:, :, ::-1]

    def cb_depth(self, m):
        d = np.frombuffer(m.data, "<u2").reshape(m.height, m.step // 2)[:, :m.width]
        self.n += 1
        if time.time() - self.t0 > 2:
            latest["fps"], self.n, self.t0 = self.n / (time.time() - self.t0), 0, time.time()
        with lock:
            latest["depth"] = d.copy()
        render()


def render():
    with lock:
        rgb, d = latest["rgb"], latest["depth"]
    if d is None:
        return
    valid = d > 0
    g = np.clip((4000 - d.astype(np.float32)) / 3800, 0, 1)
    dg = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    dg[~valid] = 0
    h, w = d.shape
    c = d[h // 2 - 5:h // 2 + 5, w // 2 - 5:w // 2 + 5]
    cv = c[c > 0]
    txt = f"center {np.median(cv) / 1000:.2f} m" if cv.size else "center --"
    cv2.drawMarker(dg, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(dg, f"{txt}  valid {valid.mean():.0%}  {latest['fps']:.1f} fps", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    left = cv2.resize(rgb, (w, h)) if rgb is not None else np.zeros((h, w, 3), np.uint8)
    ok, jpg = cv2.imencode(".jpg", np.hstack([left, dg]), [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok:
        with lock:
            latest["jpg"], latest["t"] = jpg.tobytes(), time.time()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            body = (b"<html><head><title>WRP8 HP60C</title></head><body style='margin:0;background:#111;color:#ddd;"
                    b"font-family:sans-serif'><div style='padding:6px'>WRP8 HP60C live (left RGB / right depth)</div>"
                    b"<img src='/stream' style='width:100%;max-width:1280px'></body></html>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/stream":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = 0.0
        try:
            while True:
                with lock:
                    jpg, t = latest["jpg"], latest["t"]
                if jpg is None or t == last:
                    time.sleep(0.02)
                    continue
                last = t
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    rclpy.init()
    node = Sub()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)     # 外には出さない（PC からは SSH トンネルで見る）
    print(f"配信中：http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
