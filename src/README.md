# 사진 24장 → 360° ERP 파노라마 (Jetson ERP 챌린지)

입력은 `images/` 폴더의 사진 24장뿐입니다. 순서·각도·화각은 쓰지 않고 직접 추정합니다.

## 실행

```bash
pip install numpy scipy opencv-python
python stitch.py --images sets/t01/public/images --out t01.png

# 제공된 run_eval.py 로 전체 세트 실행 + 채점
python run_eval.py --sets sets --out runs/mine \
    --cmd "python /path/to/stitch.py --images {images} --out {out}" --score
```

출력: 2048×1024 PNG (수평 맞춤, 정면 = 촬영 패턴의 1번 사진 방향).

## 처리 순서

| 단계 | 내용 | 파일 |
|---|---|---|
| 1 | SIFT 특징점(RootSIFT), 모든 쌍 매칭, 회전 전용 RANSAC. 화각은 72~77°를 훑어 초기값 선택 | `register.py` |
| 2 | 최대 신장 트리로 초기 회전 → 공통 초점거리 1개와 회전 24개를 번들 조정 | `register.py` |
| 3 | 촬영 패턴(수평 8, 위 7, 아래 7, 천장, 바닥)을 회전에 맞춤 → 사진별 슬롯, 중력 방향, 정면 | `planfit.py` |
| 4 | 추정된 기하로 특징점을 다시 매칭(반경 3 px → 1.5 px)하고 번들 조정 반복 | `stitch.py` |
| 5 | 특징점으로 못 붙인 사진(흰 벽·천장)은 빈 슬롯의 손떨림 범위(±6°)를 전부 탐색해 픽셀 직접 정렬로 배치 | `dense.py` |
| 6 | 매칭이 적은 사진은 픽셀 직접 정렬로 한 번 더 미세 조정 | `dense.py` |
| 7 | 비네팅 제거(촬영 시뮬레이션의 렌즈 모델 1 − 0.18·r²), 겹치는 영역의 밝기 비로 사진별·채널별 배율을 최소자승으로 계산 | `render.py` |
| 8 | 3배 해상도에서 역방향 매핑으로 합성 후 3×3 평균으로 축소. 가중치는 잡음 분산의 역수 × 가장자리 코사인 감쇠. 포화된 채널은 평균에서 빼고, 모든 사진이 포화된 곳은 주변 값으로 채움 | `render.py` |

## 참고한 것

- 좌표 규약·촬영 패턴·비네팅 식: 제공된 `common.py`, `make_set.py`
- 밝기 배율을 로그 비율의 최소자승 + "배율의 곱 = 1" 조건으로 푸는 방식, 코사인 가중치: `2goni/lite360GS`의 `global_align_depth_scales_4walls`, `generate_cosine_weight`
- OpenCV SIFT 좌표는 0.25 px 치우쳐 있어 보정했습니다(`register.py`의 `SIFT_BIAS`).

## 주의

- Jetson에서의 실행 시간은 측정하지 않았습니다. 개발 환경(CPU 2코어, 2세트 동시 실행)에서 세트당 58~267초였고, 5·6단계(직접 정렬)가 가장 느립니다.
- `dev_*.py`는 개발 중 정답 포즈와 비교하는 진단용이며 `stitch.py`는 `hidden/`을 읽지 않습니다.
