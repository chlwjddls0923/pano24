# src_fast: 속도 개선판 (실험)

`src/`(기준 버전)는 그대로 두고, 같은 방법을 더 빠르게 돌리는 판을 따로 둔다. 시험해 보고 나은 것을 제출에 쓴다.

| 버전 | 실행 | 바뀐 것 | 결과 |
|---|---|---|---|
| 기준 | `src/stitch.py` | - | - |
| v1 | `src_fast/stitch.py` | CPU 한 코어로 돌던 계산을 6스레드로 | 출력 그림이 기준과 바이트 단위로 같음 |
| v2 | `src_fast/stitch_gpu.py --gpu-parts render` | v1 + 출력 그림 합성을 GPU 로 | 점수 같음 |
| v3 | `src_fast/stitch_gpu.py` | v2 + 직접 정렬 후보 평가를 GPU 로 | 점수 거의 같음(10세트 평균 −0.003) |

## v1: CPU 병렬화 (계산 방법은 그대로)

- 사진 쌍 검증(RANSAC): 화각 후보 6개 × 30쌍과 전체 쌍 검증을 스레드 풀로. 쌍마다 난수 시드가 고정이라 결과가 같다 (`stitch.py`)
- RANSAC 내적 계산: 3항 einsum → 행렬곱 한 번 (`register.py`)
- 밝기 배율: 겹치는 쌍별 합계를 스레드 풀로, 원래 순서대로 모음 (`render.py`)
- 직접 정렬: 피라미드 만들기를 사진별 병렬로, 한 번에 배치하는 사진들의 정밀 맞춤을 병렬로 (`dense.py`, `stitch.py`)
- scipy 는 처음에 기다리지 않고 별도 스레드에서 미리 불러옴 (`stitch.py`, `planfit.py`, `dense.py`)

## v2, v3: GPU

- torch·CuPy 없이 `cuda-python`(driver API)만 쓴다. CUDA 커널은 `render_gpu.py` 안에 있고, 장치에 맞게 컴파일한 `weights/gpu/pano_sm*.cubin` 을 불러온다(없으면 첫 실행 때 NVRTC 로 만들어 저장).
- CUDA 준비·커널 로딩·사진 올리기는 별도 스레드에서 SIFT 와 겹친다. GPU 를 못 쓰면 CPU 로 그대로 간다.
- 출력 그림 합성(`render_gpu.py`): 출력 화소마다 사진 24장을 투영·샘플링(OpenCV remap 과 같은 1/32 픽셀 좌표)해 가중 합. 하이라이트 채우기는 CPU 코드 그대로.
- 직접 정렬(`dense_gpu.py`): `dense.eval_candidates` 를 바꾼다. 후보 회전 하나 = GPU 블록 하나로 샘플 합계 → 밝기 배율 → 잘린 오차. 후보 탐색과 정밀 맞춤이 모두 이것을 쓴다.

## 측정 (로컬 PC, Jetson 흉내: CPU 6코어·메모리 8GB, 훈련 10세트)

| 버전 | 품질 평균 / 최저 | 평균 시간 | 최장 시간 | 직접 정렬 | 출력 합성 |
|---|---|---|---|---|---|
| 기준 | 98.756 / 98.43 | 4.18초 | 6.70초 | 1.26초 | 0.90초 |
| v1 | 98.756 / 98.43 | 3.39초 | 5.14초 | 0.76초 | 0.91초 |
| v2 | 98.756 / 98.43 | 2.99초 | 4.75초 | 0.77초 | 0.39초 |
| v3 | 98.753 / 98.43 | 2.62초 | 3.20초 | 0.39초 | 0.40초 |

실제 Jetson 시간은 아직 재지 않았다(기준 버전은 Jetson 에서 이 PC 흉내보다 약 2.6배 느렸다).

## Jetson 에서

```
bash jetson/push.sh                 # src, src_fast, jetson 전송
bash jetson/setup_gpu.sh            # v2·v3 용: cuda-python 설치 + 커널 컴파일 (한 번)
bash jetson/bench.sh runs/j_base
ENTRY=src_fast/stitch.py bash jetson/bench.sh runs/j_v1
ENTRY=src_fast/stitch_gpu.py GPU_PARTS=render bash jetson/bench.sh runs/j_v2
ENTRY=src_fast/stitch_gpu.py bash jetson/bench.sh runs/j_v3
```
