"""src_fast/stitch.py + GPU.  stitch.py 는 고치지 않고 함수만 바꾼다.

GPU 로 돌릴 부분 (GPU_PARTS 환경 변수 또는 --gpu-parts, 기본 "render,dense")
  render : 출력 그림 합성(render.render_erp 의 가중 합)
  dense  : 직접 정렬의 후보 평가(dense.eval_candidates)  → coarse_search·refine 이 모두 이것을 쓴다

  - import 하자마자 별도 스레드에서 CUDA 준비 + 커널(cubin) 로딩.  사진을 읽으면 곧바로 GPU 로 올린다(SIFT 와 겹침).
  - GPU 를 못 쓰면(오류·장치 없음) CPU render_erp 로 그대로 간다.
  - 필요한 것: cuda-python (pip install cuda-python).  커널은 weights/gpu/pano_sm{XY}.cubin, 없으면 첫 실행 때 NVRTC 로 만든다
    (Jetson 에서는 jetson/setup_gpu.sh 로 미리 만든다).

usage: python src_fast/stitch_gpu.py --images DIR --out out.png [--gpu-parts render|render,dense]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_gpu as rg   # noqa: E402
import dense_gpu as dg    # noqa: E402

GPU = rg.GPURender()
GPU.start()
import stitch             # noqa: E402

_orig_load = stitch.load_images
_orig_render = stitch.render_erp
USED = {"gpu": False}


def load_images_gpu(images_dir):
    names, imgs = _orig_load(images_dir)
    GPU.start_upload(imgs)
    return names, imgs


def render_erp_gpu(*a, **k):
    if GPU.usable():
        try:
            r = GPU.render_erp(*a, **k); USED["gpu"] = True
            return r
        except Exception as e:
            GPU.err = repr(e)
    stitch.log(f"gpu: not used ({GPU.err}), CPU render")
    return _orig_render(*a, **k)


PARTS = set()


def configure(parts):
    """parts: "render,dense" 처럼. 고른 것만 GPU 로 바꾸고 나머지는 원래 CPU 함수로 둔다."""
    PARTS.clear(); PARTS.update(p for p in parts.split(",") if p)
    stitch.load_images = load_images_gpu if "render" in PARTS else _orig_load
    stitch.render_erp = render_erp_gpu if "render" in PARTS else _orig_render
    if "dense" in PARTS:
        dg.install(GPU)
    else:
        dg.dn.eval_candidates = dg._CPU


configure(os.environ.get("GPU_PARTS", "render,dense"))


def stats():
    d = {k: round(v, 3) for k, v in GPU.t.items()}
    d.update(gpu_used=USED["gpu"], gpu_error=GPU.err, gpu_parts=",".join(sorted(PARTS)),
             dense_calls=dg.STATS["calls"], dense_cands=dg.STATS["cands"], dense_gpu_s=round(dg.STATS["gpu_s"], 3),
             dense_fallback=dg.STATS["fallback"])
    return d


if __name__ == "__main__":
    import argparse
    import ast
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--gpu-parts", default=None, help='예: "render" 또는 "render,dense"')
    a = ap.parse_args()
    if a.gpu_parts is not None:
        configure(a.gpu_parts)
    cfg = dict(stitch.CFG)
    for kv in a.set + [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()]:
        k, v = kv.strip().split("=", 1)
        cfg[k] = ast.literal_eval(v)
    try:
        stitch.run(a.images, a.out, cfg, a.dump)
    except Exception:
        import traceback
        traceback.print_exc()
        if a.out and not os.path.exists(a.out):
            stitch.write_fallback(a.images, a.out)
    stitch.log(f"gpu: {stats()}")
