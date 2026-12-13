"""シミュのデータ（vla_data/part*）を LeRobot v3.0 のデータセットに変換する
  python vla/to_lerobot.py --src vla_data --out lerobot_wrp8 --repo local/wrp8_nav
・camera1 = RGB 320×240、camera2 = 深度を灰色 3ch にして 320×240 へ（最近傍で拡大）
・state = [前回の v, ω]、action = [v, ω]、task = 英語の指示文、fps = 10
・失敗（成功 False か ぶつかった）エピソードは学習に入れず、list に書き出して評価用に残す
・エピソード単位で 80 / 10 / 10 に分ける（split.json）
・元の深度（mm）は vla_data にそのまま残る（あとで深度エンコーダーに使う）
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import imageio.v3 as iio

D_MIN, D_MAX = 200.0, 4000.0      # HP60C の測れる範囲（mm）。0（測れない）は黒


def depth_to_rgb(depth_mm):
    """深度（mm, 120×160）→ 灰色 3ch（240×320）。近いほど明るい。学習と実機で必ず同じ処理にする"""
    d = depth_mm.astype(np.float32)
    g = np.where(d > 0, 255.0 * (1.0 - (np.clip(d, D_MIN, D_MAX) - D_MIN) / (D_MAX - D_MIN)), 0.0).astype(np.uint8)
    g = g.repeat(2, axis=0).repeat(2, axis=1)              # 最近傍で 2 倍
    return np.repeat(g[..., None], 3, axis=2)


def episodes(src):
    parts = sorted(glob.glob(os.path.join(src, "part*")))
    if not parts and os.path.exists(os.path.join(src, "episodes.jsonl")):
        parts = [src]                                       # part に分かれていないフォルダ
    for part in parts:
        for line in open(os.path.join(part, "episodes.jsonl"), encoding="utf-8"):
            m = json.loads(line)
            base = os.path.join(part, f"ep_{m['episode']:05d}")
            if os.path.exists(base + ".npz") and os.path.exists(base + "_rgb.mp4"):
                yield m, base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="vla_data")
    p.add_argument("--out", default="lerobot_wrp8")
    p.add_argument("--repo", default="local/wrp8_nav")
    p.add_argument("--limit", type=int, default=0, help="試しに最初の N 回だけ")
    a = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    a.out = os.path.abspath(a.out)          # 相対パスだと画像フォルダが作られなかった
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    features = {
        "observation.images.camera1": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.images.camera2": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["prev_cmd_v", "prev_cmd_w"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["v", "w"]},
    }
    # 画像の書き出しを 4 本の糸（スレッド）で同時に行う（1 本だと 1 回 1〜2 分かかった）
    # 動画は H.264（標準の AV1 は作るのがとても遅かった）
    from lerobot.configs.video import RGBEncoderConfig
    ds = LeRobotDataset.create(repo_id=a.repo, fps=10, features=features, root=a.out, robot_type="wrp8", use_videos=True,
                               rgb_encoder=RGBEncoderConfig(vcodec="h264"),
                               streaming_encoding=True)   # PNG を書かずにそのまま動画へ（PNG 書き出しで待たされていた）

    used, failed = [], []
    for m, base in episodes(a.src):
        if a.limit and len(used) >= a.limit:
            break
        # DAgger のデータは、VLA がぶつかった・失敗した回こそ大事（記録してある動きはいつもお手本の正解）
        ok = m.get("dagger") or (m["success"] and not m["collided"])
        if not ok:
            failed.append(m)
            continue
        rgb = iio.imread(base + "_rgb.mp4")
        z = np.load(base + ".npz")
        n = min(len(rgb), len(z["depth"]), len(z["action"]))
        for i in range(n):
            ds.add_frame({
                "observation.images.camera1": rgb[i],
                "observation.images.camera2": depth_to_rgb(z["depth"][i]),
                "observation.state": z["state"][i].astype(np.float32),
                "action": z["action"][i].astype(np.float32),
                "task": m["text"],
            })
        ds.save_episode()
        used.append(dict(m, frames=n))
        print(f"{len(used):4d}  ep {m['episode']:5d}  {n:4d} コマ  「{m['text']}」", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()

    # エピソード単位で 80/10/10（変換後の番号で）
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(used))
    n_val = n_test = max(1, len(used) // 10)
    split = {"val": sorted(int(i) for i in idx[:n_val]), "test": sorted(int(i) for i in idx[n_val:n_val + n_test]),
             "train": sorted(int(i) for i in idx[n_val + n_test:])}
    json.dump(dict(split=split, source_episodes=[u["episode"] for u in used], failed=failed),
              open(os.path.join(a.out, "split.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"できた：{len(used)} 回（{sum(u['frames'] for u in used)} コマ）、学習に使わない失敗 {len(failed)} 回 → {a.out}")


if __name__ == "__main__":
    main()
