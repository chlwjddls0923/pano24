# pano24

온디바이스 인공지능 팀 과제(Team5): Jetson ERP 챌린지. 원근 사진 24장 → 360° ERP 파노라마(2048×1024), Jetson Orin Nano Super에서 실행.

## 구성

| 경로 | 내용 | 커밋 |
|---|---|---|
| `src/` | 스티칭 코드(v2, AI 미사용). 진입점 `stitch.py` | O |
| `scripts/run_sets.sh` | 세트 여러 개 실행·시간·채점(개발용) | O |
| `jetson/` | Jetson 전송·환경·측정·채점 스크립트 | O |
| `docs/` | 계획, 코드 분석, 이전 작업 기록 | O |
| `legacy/v1/` | 첫 번째 버전 코드(98.28, 참고용) | O |
| `data/challenge/` | 제공 스크립트(`common.py`, `make_set.py`, `score.py`, `run_eval.py`)와 안내 자료 | X |
| `data/train/` | 훈련 세트 `sets/t01~t10`, 원본 파노라마 `panos/` | X |
| `data/archive/` | 받은 zip 원본과 압축 푼 것(이전 결과 이미지 포함) | X |
| `data/reference/` | 참고 레포 lite360GS(라이선스 미확인, 큰 이미지 포함) | X |
| `runs/` | 실행 결과 | X |

제공 데이터와 결과 이미지는 챌린지 밖에서 쓰거나 외부에 공개하면 안 되므로 커밋하지 않는다.

## 실행 (Mac)

```bash
python3.10 -m venv .venv && .venv/bin/pip install numpy scipy opencv-python scikit-image torch lpips
.venv/bin/python src/stitch.py --images data/train/sets/t01/public/images --out runs/t01.png
scripts/run_sets.sh runs/mac_v2            # 10세트 실행 + 채점
```

Jetson은 [jetson/README.md](jetson/README.md), 계획은 [docs/plan.md](docs/plan.md) 참고.
