"""진단용: 한 세트를 실행하면서 함수별 시간과 그 구간에 일한 코어 수를 잰다 (Jetson에서 실행).

usage: python scripts/dev_timeline.py IMAGES_DIR OUT.png
  label        : 함수
  calls        : 호출 횟수
  sum_s        : 호출 시간의 합 (여러 스레드에서 동시에 돌면 실제 시간보다 크다)
  start, end   : 첫 호출 시작, 마지막 호출 끝 (프로그램 시작 기준, 초)
  cores        : start~end 사이에 장치 전체에서 일한 코어 수 평균 (/proc/stat, 장치가 한가할 때만 의미가 있다)
"""
import os, sys, time, threading

T_START = time.time()
if os.environ.get("PANO_SWITCH"):
    sys.setswitchinterval(float(os.environ["PANO_SWITCH"]))      # experiment: interpreter lock hand-over interval
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
images, out = sys.argv[1:3]

SAMPLES = []          # (time, busy jiffies, total jiffies)
STOP = threading.Event()


def cpu_now():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v) - v[3] - v[4], sum(v)


def sampler():
    while not STOP.is_set():
        b, t = cpu_now(); SAMPLES.append((time.time(), b, t)); time.sleep(0.01)


if os.path.exists("/proc/stat"):
    threading.Thread(target=sampler, daemon=True).start()

import stitch_gpu as sg            # noqa: E402
stitch = sg.stitch
import dense as dn                 # noqa: E402
import render as rd                # noqa: E402
T_IMP = time.time()

REC = {}; L = threading.Lock()


def wrap(obj, name, label=None):
    if not hasattr(obj, name):
        return
    fn = getattr(obj, name); label = label or name

    def w(*a, **k):
        t0 = time.time()
        try:
            return fn(*a, **k)
        finally:
            t1 = time.time()
            with L:
                r = REC.setdefault(label, [0, 0.0, t0, t1]); r[0] += 1; r[1] += t1 - t0; r[2] = min(r[2], t0); r[3] = max(r[3], t1)
    setattr(obj, name, w)


for n in ("load_images", "feature_stage", "extract_sift", "match_desc", "ransac_rotation_batch", "spanning_tree", "global_poses",
          "bundle_adjust", "fit_plan", "guided_matches", "match_pairs", "quantize_desc", "prep_all", "prep_photo", "gain_inputs", "estimate_gains", "weight_table",
          "render_erp", "save_png"):
    wrap(stitch, n)
for n in ("Pyramid", "SlotView", "coarse_search", "refine", "eval_candidates"):
    wrap(dn, n, "dn." + n)
for n in ("fill_pushpull", "finish"):
    wrap(rd, n, "rd." + n)
for n in ("start", "start_upload", "render_erp", "accumulate", "usable", "ready"):
    wrap(sg.GPU, n, "gpu." + n)
sg.stitch.render_erp = sg.render_erp_gpu if "render" in sg.PARTS else stitch.render_erp
import numpy as _np                 # noqa: E402
wrap(_np, "percentile", "np.percentile"); wrap(_np, "flatnonzero", "np.flatnonzero")
_GPU_START = sg.GPU.start


def _start_and_wrap(*a, **k):        # the driver functions exist once the GPU thread has loaded them
    r = _GPU_START(*a, **k)
    sg.GPU.done.wait(20)
    cu = getattr(sg.GPU, "cu", None)
    for n in ("cuMemcpyDtoH", "cuMemcpyHtoD", "cuStreamSynchronize", "cuLaunchKernel", "cuMemAlloc", "cuMemFree"):
        if cu is not None:
            wrap(cu, n, "cu." + n)
    return r


if os.environ.get("PANO_CU"):
    sg.GPU.start = _start_and_wrap
wrap(stitch, "render_erp", "render_erp(all)")

cfg = stitch.parse_settings(dict(stitch.CFG), [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()])
T0 = time.time(); stitch.T0 = T0
stitch.main_guarded(lambda: stitch.run(images, out, cfg, None), images, out)
T1 = time.time()
STOP.set()


def cores(a, b):
    s = [x for x in SAMPLES if a - 0.011 <= x[0] <= b + 0.011]
    if len(s) < 2 or s[-1][2] == s[0][2]:
        return float("nan")
    return (s[-1][1] - s[0][1]) / (s[-1][2] - s[0][2]) * os.cpu_count()


print(f"\nimport {T_IMP - T_START:.3f} s (cores {cores(T_START, T_IMP):.1f})   run {T1 - T0:.3f} s (cores {cores(T0, T1):.1f})")
print(f"{'label':24s} {'calls':>5s} {'sum_s':>7s} {'start':>6s} {'end':>6s} {'span':>6s} {'cores':>5s}")
for k, (c, s, a, b) in sorted(REC.items(), key=lambda kv: kv[1][2]):
    print(f"{k:24s} {c:5d} {s:7.3f} {a - T0:6.3f} {b - T0:6.3f} {b - a:6.3f} {cores(a, b):5.1f}")
# idle picture: busy cores in 0.1 s slices
row = []
t = T0
while t < T1:
    row.append(f"{cores(t, min(t + 0.1, T1)):.0f}")
    t += 0.1
print("busy cores per 0.1 s:", " ".join(row))
print("gpu:", sg.stats())
sys.stdout.flush()
os._exit(0)
