# pano24

사진 24장(864×648)으로 360° 파노라마(2048×1024 PNG)를 만든다. AI 모델 없이 Jetson에서 세트당 약 3.5초(수업용 Jetson, 훈련 10세트 평균), 품질 98.75점.

## 실행 (Mac, Jetson)

```bash
git clone https://github.com/chlwjddls0923/pano24 && cd pano24
bash setup.sh                          # 처음 한 번 (파이썬 3.10~3.13, gcc 또는 clang 필요)
bash run.sh 사진폴더 결과.png          # 세트 하나
bash run.sh                            # data/ 아래 모든 세트 → results/
```

- 사진 넣는 법: [data/README.md](data/README.md). 다른 경로는 `DATA=/경로/sets bash run.sh`.
- 이미 만든 파이썬 환경을 쓸 때: `PY=/경로/python bash setup.sh`, `PY=/경로/python bash run.sh ...`
- Mac은 GPU 없이 CPU로 계산한다. Jetson에서 GPU나 C 코드를 못 쓰면 느려질 뿐 결과는 나온다.

## 브랜치

| 브랜치 | 내용 |
|---|---|
| `main` | 실행에 필요한 것만. 검증을 마친 가장 빠른 버전(지금은 C 버전) |
| `c` | C 버전 개발: 성능 비교, C로 바꾼 과정, 검증, 남은 한계 |
| `python` | 파이썬 버전과 과제 설명, 버전별 기록 |

`main`의 코드는 직접 고치지 않는다. `c`나 `python`에서 검증한 버전만 옮긴다.
