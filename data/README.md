# 사진 넣는 곳

`t01`~`t10` 폴더에 세트마다 사진 24장(864×648)을 넣는다. 사진이 없는 폴더는 건너뛴다.

```
data/t01/*.jpg                   사진만 바로 넣기
data/t01/public/images/*.jpg     제공된 세트를 폴더째 넣기
```

그다음 `bash run.sh` → `results/t01.png` ~ `results/t10.png`.
다른 곳에 있는 데이터는 `DATA=/경로/sets bash run.sh`.
제공 데이터는 외부 공개가 금지되어 있어 사진은 커밋되지 않는다.
