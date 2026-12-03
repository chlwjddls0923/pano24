"""진단용: 속도 개선판(stitch_gpu) 의 함수별 시간을 잰다 (Jetson 에서 실행).

usage: python scripts/dev_profile_fast.py src_fast IMAGES_DIR OUT.png [GPU_PARTS]
  함수마다 호출 횟수, 걸린 시간 합(sum_s, 스레드별 합), 처음 시작~마지막 끝(span_s), 시작·끝 시각을 출력한다.
  설정은 STITCH_SET 환경 변수로 바꾼다. 프로세스 시작~파이썬 코드 시작, import 시간도 따로 보여 준다.
"""
import os, sys, time, threading
def since_start():
    st = open('/proc/self/stat').read().rsplit(')', 1)[1].split()
    return float(open('/proc/uptime').read().split()[0]) - int(st[19]) / os.sysconf('SC_CLK_TCK')
T_PY = since_start()
src, images, out = sys.argv[1:4]
if len(sys.argv) > 4: os.environ["GPU_PARTS"] = sys.argv[4]
sys.path.insert(0, src)
t = time.time()
import stitch_gpu as sg
stitch = sg.stitch
import cv2, numpy as np
import dense as dn, render as rd, render_gpu as rg
T_IMP = time.time() - t
REC = {}; L = threading.Lock()
def wrap(obj, name, label=None):
    fn = getattr(obj, name); label = label or name
    def w(*a, **k):
        t0 = time.time()
        try: return fn(*a, **k)
        finally:
            t1 = time.time()
            with L:
                r = REC.setdefault(label, [0, 0.0, t0, t1]); r[0] += 1; r[1] += t1 - t0; r[2] = min(r[2], t0); r[3] = max(r[3], t1)
    setattr(obj, name, w)
for n in ("load_images", "prep_photo", "extract_sift", "match_desc", "ransac_rotation", "bundle_adjust", "fit_plan",
          "guided_matches", "estimate_gains", "render_erp", "global_poses", "feature_stage"):
    wrap(stitch, n)
wrap(cv2, "imwrite"); wrap(cv2, "cvtColor")
for n in ("Pyramid", "SlotView", "coarse_search", "refine", "reference_view", "eval_candidates", "Target"):
    wrap(dn, n, "dn." + n)
wrap(rg, "finish", "rg.finish") if hasattr(rg, "finish") else wrap(rd, "finish", "rd.finish"); wrap(rd, "fill_pushpull", "rd.fill_pushpull"); wrap(np, "percentile", "np.percentile")
wrap(sg.GPU, "accumulate", "gpu.accumulate")
T0 = time.time(); stitch.T0 = T0
cfg = dict(stitch.CFG)
import ast
for kv in [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()]:
    k_, v_ = kv.strip().split("=", 1); cfg[k_] = ast.literal_eval(v_)
stitch.run(images, out, cfg, None)
T1 = time.time()
print(f"\nPROFILE  before-python-code {T_PY:.2f}s  imports {T_IMP:.2f}s  run {T1 - T0:.2f}s  gpu {sg.stats()}")
print(f"{'function':20s} {'calls':>6s} {'sum_s':>8s} {'span_s':>7s} {'start':>6s} {'end':>6s}")
for k, (c, s, a, b) in sorted(REC.items(), key=lambda kv: kv[1][2]):
    print(f"{k:20s} {c:6d} {s:8.3f} {b - a:7.3f} {a - T0:6.2f} {b - T0:6.2f}")
print("END", f"{since_start():.2f}", flush=True)
