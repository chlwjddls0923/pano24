# 직접 실행 예: mamba run -n pano python /home/team5/pano24_c/python/stitch_gpu.py --images /home/team5/pano24_c/data/t01 --out /home/team5/pano24_c/results/t01.png
# 직접 실행 (추천, conda activate 불필요): /home/team5/miniforge3/envs/pano/bin/python /home/team5/pano24_c/python/stitch_gpu.py --images /home/team5/pano24_c/data/t01 --out /home/team5/pano24_c/results/t01.png
# 평가 직전 미리 실행 (첫 세트가 약 2초 느린 것을 막는다): /home/team5/miniforge3/envs/pano/bin/python /home/team5/pano24_c/python/stitch_gpu.py --images /home/team5/pano24_c/data/test --out /home/team5/pano24_c/results/test.png
"""python/stitch.py + GPU.  stitch.py 는 고치지 않고 함수만 바꾼다.

GPU 로 돌릴 부분 (GPU_PARTS 환경 변수 또는 --gpu-parts, 기본 "render,dense")
  render : 출력 그림 합성(render.render_erp 의 가중 합)
  dense  : 직접 정렬의 후보 평가(dense.eval_candidates)  → coarse_search·refine 이 모두 이것을 쓴다

  - 특징점 짝짓기가 끝나면 별도 스레드에서 CUDA 준비 + 커널(cubin) 로딩 + 사진 올리기를 시작한다
    (그 뒤 단계는 한 코어만 쓰므로 남는 코어로 처리. SIFT·짝짓기 동안에는 여섯 코어를 모두 그쪽에 준다).
  - GPU 를 못 쓰면(장치·패키지 없음, 준비 실패, 실행 중 오류) 그 부분만 CPU 로 그대로 간다.
  - 필요한 것: cuda-python (pip install cuda-python).  커널은 weights/gpu/pano_sm{XY}.cubin, 없으면 첫 실행 때 NVRTC 로 만든다
    (Jetson 에서는 jetson/setup_gpu.sh 로 미리 만든다).

usage: python python/stitch_gpu.py --images DIR --out out.png [--gpu-parts render|render,dense]
"""
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
CHILD_LIMIT_S = 90          # the slowest validation set needs about 10 s with the GPU


PREFETCH_LIST = os.path.join(os.path.dirname(HERE), "weights", "prefetch.txt")


class Args:
    images = out = dump = gpu_parts = None


def plain_args(argv):
    """The arguments in their usual plain form (--images DIR --out FILE, also --dump F, --gpu-parts P, --set k=v,
    each as "--name value" or "--name=value"), read without argparse: building its parser costs about 0.01 s on the
    Jetson.  Anything else (abbreviations, unknown or missing things): None, and argparse deals with it as before."""
    a = Args(); a.set = []
    names = {"--images": "images", "--out": "out", "--dump": "dump", "--gpu-parts": "gpu_parts", "--set": "set"}
    k = 0
    while k < len(argv):
        name, eq, val = argv[k].partition("=")
        if name not in names:
            return None
        if not eq:
            k += 1
            if k >= len(argv) or argv[k].startswith("-"):
                return None
            val = argv[k]
        if name == "--set":
            a.set.append(val)
        elif getattr(a, names[name]) is not None:
            return None                         # given twice
        else:
            setattr(a, names[name], val)
        k += 1
    return a if a.images else None


def prefetch():
    """Asks the system to read the library files of a normal run (listed once by --prefetch-list, see the bottom of
    this file) in one go.  When they are not in memory yet (first run after a restart), importing them page by
    page from an SD card is slow; when they are, this costs a millisecond."""
    if os.environ.get("PANO_PREFETCH", "1") == "0":
        return
    try:                                        # the photos first: a new set is not in memory yet, and the worker
        d = None                                # process needs them as soon as its imports are done
        for k, a in enumerate(sys.argv):
            if a == "--images" and k + 1 < len(sys.argv):
                d = sys.argv[k + 1]
            elif a.startswith("--images="):
                d = a.split("=", 1)[1]
        if d and os.environ.get("PANO_PREFETCH_PHOTOS", "1") != "0":
            for n in os.listdir(d):
                if n.lower().endswith((".jpg", ".jpeg", ".png")):
                    fd = os.open(os.path.join(d, n), os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                    os.close(fd)
    except Exception:
        pass
    try:
        with open(PREFETCH_LIST) as fh:
            for path in fh.read().split("\n"):
                if path:
                    try:
                        fd = os.open(path, os.O_RDONLY)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                        os.close(fd)
                    except OSError:
                        pass
    except Exception:
        pass


def write_prefetch_list():
    """The shared libraries this process has loaded, biggest first (run once per device after a normal run)."""
    files = set()
    for line in open("/proc/self/maps"):
        p = line.split(None, 5)[-1].strip() if line.count("/") else ""
        if p.startswith("/") and ".so" in p and os.path.isfile(p) and os.path.getsize(p) > (256 << 10):
            files.add(p)
    order = sorted(files, key=lambda p: -os.path.getsize(p))
    small = set()                               # the Python modules themselves (compiled files), after the libraries
    for m in list(sys.modules.values()):
        for p in (getattr(m, "__cached__", None), getattr(m, "__file__", None)):
            if p and os.path.isfile(p) and p not in files:
                small.add(p)
    with open(PREFETCH_LIST, "w") as fh:
        fh.write("\n".join(order + sorted(small)) + "\n")
    return len(order) + len(small)


def supervise():
    """Fork before anything heavy is imported.  The child does the work and returns from here; the parent only
    waits.  If the child crashes (a CUDA driver crash kills the process, no Python exception) or hangs, the
    parent returns too and redoes the set on the CPU."""
    import signal
    try:
        pid = os.fork()
    except OSError:
        return
    if pid == 0:
        try:                                    # 1 = no core dump even with a crash handler (writing it took minutes)
            import resource
            resource.setrlimit(resource.RLIMIT_CORE, (1, resource.getrlimit(resource.RLIMIT_CORE)[1]))
        except Exception:
            pass
        return

    # this process only waits: let it get the library files and the photos off the disk.  In a thread, so that a slow
    # disk can never make it late for the end of the worker process
    threading.Thread(target=prefetch, daemon=True).start()

    def late(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, late); signal.alarm(CHILD_LIMIT_S)
    try:
        status = os.waitpid(pid, 0)[1]
        signal.alarm(0)
        if status == 0:
            os._exit(0)
        why = f"status {status}"
    except TimeoutError:
        why = f"no result after {CHILD_LIMIT_S} s"
        os.kill(pid, signal.SIGKILL)
    print(f"GPU run failed ({why}): starting again on the CPU", flush=True)
    os.environ["PANO_CPU_ONLY"] = "1"
    os.environ["PANO_NATIVE"] = "0"             # the crash may also have come from the compiled C code


if __name__ == "__main__" and hasattr(os, "fork"):
    supervise()
sys.path.insert(0, HERE)
import malloc_tune       # noqa: E402,F401  before anything allocates: see malloc_tune.py
import blas_threads       # noqa: E402,F401  first: decides the BLAS threads before numpy is imported
import early              # noqa: E402  numpy and OpenCV, the two slow imports
ARGS = plain_args(sys.argv[1:]) if __name__ == "__main__" else None
if ARGS is not None and not ARGS.set and not os.environ.get("STITCH_SET", "").strip() and not os.environ.get("PANO_CPU_ONLY"):
    # a normal run: the photos are read and their features extracted from now on, while the rest is imported.
    # Not with changed settings, and not in the second attempt after a crash (that one runs as plainly as possible)
    early.start(ARGS.images)
import render_gpu as rg   # noqa: E402
import dense_gpu as dg    # noqa: E402

GPU = rg.GPURender()
import stitch             # noqa: E402

_orig_load = stitch.load_images
_orig_render = stitch.render_erp
USED = {"gpu": False}


def gpu_start(imgs):
    if PARTS:
        GPU.start()
        if "render" in PARTS:
            GPU.start_upload(imgs)


stitch.HOOKS["after_match"].append(gpu_start)


def render_erp_gpu(*a, **k):
    if GPU.usable():
        # in a helper thread with a deadline: a GPU call that never returns must not cost the whole set
        box = {}

        def work():
            try:
                box["r"] = GPU.render_erp(*a, **k)
            except Exception as e:
                box["e"] = repr(e)
        t = threading.Thread(target=work, daemon=True)
        t.start(); t.join(rg.GPU_WAIT_S)
        if "r" in box:
            USED["gpu"] = True
            return box["r"]
        GPU.err = box.get("e") or f"render did not finish within {rg.GPU_WAIT_S} s"
        GPU.gave_up = True
    stitch.log(f"gpu: not used ({GPU.err}), CPU render")
    return _orig_render(*a, **k)


PARTS = set()


def configure(parts):
    """parts: "render,dense" 처럼. 고른 것만 GPU 로 바꾸고 나머지는 원래 CPU 함수로 둔다."""
    PARTS.clear(); PARTS.update(p for p in parts.split(",") if p)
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
             dense_fallback=dg.STATS["fallback"], dense_error=dg.STATS["error"])
    return d


if __name__ == "__main__":
    if "--prefetch-list" in sys.argv:           # set-up, once per device: python python/stitch_gpu.py --prefetch-list
        import cv2                              # noqa: F401  (everything a run loads, including the GPU driver)
        GPU.start(); GPU.ready()
        print(f"prefetch list: {write_prefetch_list()} files -> {PREFETCH_LIST}", flush=True)
        os._exit(0)
    a = ARGS
    if a is None:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--images", required=True)
        ap.add_argument("--out", default=None)
        ap.add_argument("--dump", default=None)
        ap.add_argument("--set", action="append", default=[])
        ap.add_argument("--gpu-parts", default=None, help='예: "render" 또는 "render,dense"')
        a = ap.parse_args()
    if a.gpu_parts is not None:
        configure(a.gpu_parts)
    if os.environ.get("PANO_CPU_ONLY"):
        configure("")
    cfg = stitch.parse_settings(dict(stitch.CFG), a.set + [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()])
    if os.environ.get("PANO_CPU_ONLY"):
        cfg["budget_s"] = min(cfg["budget_s"], 180.0)       # part of the 300 s is already used
    stitch.main_guarded(lambda: stitch.run(a.images, a.out, cfg, a.dump), a.images, a.out)
    try:
        stitch.log(f"gpu: {stats()}")
    except Exception:
        pass
    if os.environ.get("PANO_WRITE_PREFETCH") == "1":           # set-up only: remember which library files a run loads
        try:
            stitch.log(f"prefetch list: {write_prefetch_list()} files")
        except Exception as e:
            stitch.log(f"prefetch list not written ({e!r})")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)                               # the PNG is written: skip interpreter and CUDA teardown
