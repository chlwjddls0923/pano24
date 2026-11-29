# Jetson에서 시간 측정

채점(LPIPS, torch)은 Mac에서 한다. Jetson에서는 `stitch.py` 실행과 시간 측정만 한다.
그래서 Jetson 환경에는 numpy, scipy, opencv만 있으면 된다.

접속 주소는 저장소에 적지 않는다. 셸에서 환경 변수로 넘긴다.

```bash
export JETSON=사용자@호스트      # Tailscale 이름 또는 ~/.ssh/config 별칭
```

## 1. 코드와 입력 사진 보내기 (Mac)

```bash
jetson/push.sh                   # src/, jetson/, sets/*/public 만 보냄 (정답 hidden/ 은 보내지 않음)
```

## 2. 환경 만들기 (Jetson, 처음 한 번, ~/choi/.venv)

```bash
ssh $JETSON
cd ~/choi && bash jetson/setup.sh
```

## 3. 측정 (Jetson)

guest 계정은 공용이라 `run_eval.py`(같은 사용자의 새 프로세스를 모두 종료)는 쓰지 않고, 같은 방식(명령 시작~종료 시간)으로 재는 `bench.sh`를 쓴다.

```bash
cd ~/choi && bash jetson/bench.sh runs/jetson_v2
```

- 전원 모드(MAXN SUPER), CPU·GPU 정보, 세트별 시간과 단계별 로그를 `runs/jetson_v2/`에 남긴다.
- 공식 조건과 같게 세트를 하나씩 순서대로 실행한다.

## 4. 결과 가져와서 채점 (Mac)

```bash
jetson/pull_and_score.sh runs/jetson_v2
```
