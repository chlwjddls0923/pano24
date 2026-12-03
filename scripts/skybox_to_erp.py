"""Matterport3D 스카이박스(정육면체 6면) → ERP 파노라마.

usage: python scripts/skybox_to_erp.py --zips data/mp3d/zips --out data/mp3d/erp --per_scan 4 --seed 0
  건물 zip마다 지점(파노라마)을 per_scan개 무작위로 골라 4096×2048 JPG로 저장한다.
면 배치(가장자리 픽셀 비교로 확인): skybox1→2→3→4 가 오른쪽으로 도는 옆면(앞·오른쪽·뒤·왼쪽),
skybox0 = 위(아래 가장자리가 skybox1과 맞닿음), skybox5 = 아래(위 가장자리가 skybox1과 맞닿음).
좌표 규약은 제공된 common.py와 같다: x 오른쪽, y 위, z 앞.
"""
import argparse
import glob
import os
import zipfile

import cv2
import numpy as np


def erp_dirs(W, H):
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1).astype(np.float32)


def cube_to_erp(faces, W=4096):
    """faces: dict k -> image (skybox k). Returns W x W/2 ERP."""
    H = W // 2
    S = faces[1].shape[0]
    d = erp_dirs(W, H)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    out = np.zeros((H, W, 3), np.float32)
    # (face id, mask, u, v) with u, v in [-1, 1] (u right, v down in the face image)
    defs = [
        (1, (az >= ax) & (az >= ay) & (z > 0), x / az, -y / az),     # front  +z
        (2, (ax >= ay) & (ax >= az) & (x > 0), -z / ax, -y / ax),    # right  +x
        (3, (az >= ax) & (az >= ay) & (z < 0), -x / az, -y / az),    # back   -z
        (4, (ax >= ay) & (ax >= az) & (x < 0), z / ax, -y / ax),     # left   -x
        (0, (ay >= ax) & (ay >= az) & (y > 0), x / ay, z / ay),      # up     +y
        (5, (ay >= ax) & (ay >= az) & (y < 0), x / ay, -z / ay),     # down   -y
    ]
    for k, m, u, v in defs:
        mx = ((u + 1) * 0.5 * S - 0.5).astype(np.float32)
        my = ((v + 1) * 0.5 * S - 0.5).astype(np.float32)
        img = cv2.remap(faces[k].astype(np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out[m] = img[m]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per_scan", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=4096)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for zp in sorted(glob.glob(os.path.join(a.zips, "*.zip"))):
        scan = os.path.basename(zp)[:-4]
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in zf.namelist() if n.endswith("_sami.jpg")]
            panos = sorted({os.path.basename(n).split("_skybox")[0] for n in names})
            pick = rng.choice(panos, size=min(a.per_scan, len(panos)), replace=False)
            for pid in pick:
                faces = {}
                for k in range(6):
                    n = [x for x in names if f"{pid}_skybox{k}_sami.jpg" in x][0]
                    faces[k] = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                dst = os.path.join(a.out, f"{scan}_{pid[:8]}.jpg")
                cv2.imwrite(dst, cube_to_erp(faces, a.width), [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(dst, flush=True)
