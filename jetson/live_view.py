"""Jetson のシミュ（DAgger・評価）の様子をブラウザで見る
  python3 live_view.py [--port 8091] [--log ~/wrp8/dagger1.log]
  → 同じ Wi-Fi の PC・スマホで http://<Jetson の住所>:8091
・dagger.py --live が書く /dev/shm/wrp8_live.jpg を、動画（MJPEG、1 秒に約 10 コマ）で流す
・下に、ログの最後の 15 行（何回目・成功・ぶつかり）を 2 秒ごとに出す
"""
import argparse
import html
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LIVE = "/dev/shm/wrp8_live.jpg"
PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WRP8 シミュ ライブ</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;margin:8px}img{width:100%;max-width:960px}
pre{font-size:12px;white-space:pre-wrap;background:#222;padding:6px}</style>
<h3>WRP8 シミュ ライブ（左：カメラ、右：深度）</h3><img src="/stream"><pre id="log">…</pre>
<script>setInterval(async()=>{try{document.getElementById('log').textContent=await (await fetch('/log')).text()}catch(e){}},2000)</script>"""


class H(BaseHTTPRequestHandler):
    log_path = ""

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/log":
            try:
                lines = [l for l in open(self.log_path, encoding="utf-8", errors="replace")
                         if "コマ" in l or "成功" in l or "VLA を" in l or "Error" in l]
                txt = "".join(lines[-15:])
            except OSError:
                txt = "（ログがない）"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(txt.encode())
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            last = 0
            try:
                while True:
                    try:
                        mt = os.path.getmtime(LIVE)
                        if mt != last:
                            last = mt
                            jpg = open(LIVE, "rb").read()
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except OSError:
                        pass
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--log", default=os.path.expanduser("~/wrp8/dagger1.log"))
    a = p.parse_args()
    H.log_path = a.log
    print(f"http://0.0.0.0:{a.port} で配信中（{html.escape(a.log)}）", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
