# RainGuard 분석 가이드

비 오는 날 자율주행 AI의 객체 인식 성능은 얼마나 달라질까? Colab과 YOLO로 맑은 날과 비 오는 날을 비교한 분석 코드와 결과를 정리한 문서입니다.

> 이 문서는 초안입니다. 본인 파일 이름과 경로에 맞게 고쳐서 사용하세요.

---

## 1. 프로젝트 개요

**질문**: 비가 오는 환경에서 자율주행차의 객체 인식 성능은 얼마나 달라질까?

| 항목 | 내용 |
|---|---|
| 자료 | AI-Hub 승용 자율주행차 악천후 데이터 (2D 라벨, 전방 카메라 사진) |
| 모델 | 사전학습 YOLO (`yolov8n`), 추가 학습 없음 |
| 도구 | Python, Pandas, Google Colab, VS Code |
| 비교 | 맑음 vs 비 (낮 시간대 사진만, 터널 장면 제외) |
| 평가 | 정답 라벨과 비교한 재현율, 정밀도, F1 |

### 핵심 결과 (차량)

| 차량 | 맑음 | 비 | 변화 |
|---|---|---|---|
| 재현율 | 69.1% | 41.2% | 약 28%p 하락 |
| 정밀도 | 76.1% | 53.4% | 약 23%p 하락 |
| F1 | 0.724 | 0.465 | 약 26%p 하락 |

- 비 장면 38개 중 84%가 맑음 평균보다 재현율이 낮았습니다.
- 사람은 맑음 정답이 24개뿐이라 비교하지 않았습니다.

---

## 2. 실행 순서와 준비물

셀은 **위에서 아래로 순서대로** 실행합니다. 뒤의 셀은 앞의 셀이 만든 변수(`items`, `CONF` 등)를 이어서 씁니다.

| 순서 | 어디서 | 하는 일 |
|---|---|---|
| 3.1 | Colab | 라벨을 읽고 사진 목록(`pick_list.csv`) 만들기 |
| 3.2 | VS Code (내 PC) | 목록대로 사진을 폴더로 모으기 |
| 3.3 | Colab | YOLO 실행과 채점 |
| 3.4 | Colab | 장면별 확인과 그래프 |
| 3.5 | Colab | 재현율이 낮은 장면 확인 |

**필요한 파일**

| 파일 | 설명 |
|---|---|
| `VL.zip` | AI-Hub 라벨링 데이터 (Validation) |
| `VS.zip` | AI-Hub 원천데이터 (Validation, 이미지) |
| `picked_clear.zip`, `picked_rain.zip` | 3.2에서 모은 사진을 압축한 파일 |

> AI-Hub 사진과 라벨은 이 저장소에 올리지 않았습니다. 각자 AI-Hub에서 받아야 합니다.

---

## 3. 단계별 코드

### 3.1 라벨 읽기와 사진 목록 만들기 (Colab)

`VL.zip`을 Colab에 업로드한 뒤 실행합니다. 낮 시간대의 맑음과 비 사진을 고르고, 터널 장면은 제외합니다. 비는 장면마다 15장씩 고르게 뽑아 맑음과 사진 수를 맞춥니다.

```python
import os, re, json, zipfile
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

TUNNEL = ['21_162711_221011', '21_163531_221011', '22_070602_221019', '22_070722_221019',
          '22_071202_221019', '22_071542_221019', '22_071602_221019', '22_071622_221019',
          '22_071802_221019', '22_071922_221019', '22_072602_221019', '22_072622_221019',
          '22_072942_221019', '22_073902_221019', '22_074102_221019']
GROUP_GT = {'vehicle': '차량', 'truck': '차량', 'bus': '차량', 'schoolBus': '차량',
            'policeCar': '차량', 'ambulance': '차량', 'otherCar': '차량',
            'pedestrian': '사람', 'rider': '사람'}
GROUP_YOLO = {'car': '차량', 'truck': '차량', 'bus': '차량', 'person': '사람'}
CONF, MIN_SIDE, IOU_T = 0.25, 30, 0.5
RAIN_PER_SCENE = 15

def to_box(a):
    p = a.get('polygon')
    if p:
        return [min(p[0::2]), min(p[1::2]), max(p[0::2]), max(p[1::2])]
    return a.get('bbox')

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0

by_scene = defaultdict(list)
with zipfile.ZipFile('/content/VL.zip') as z:
    for n in z.namelist():
        parts = n.replace('\\', '/').split('/')
        if not n.lower().endswith('.json') or '2D' not in parts:
            continue
        d = json.loads(z.read(n).decode('utf-8'))
        env = d.get('Environment_meta', {})
        weather, hour = env.get('weather'), str(env.get('time', ''))[:2]
        stem = os.path.splitext(parts[-1])[0]
        scene = re.search(r'(\d\d_\d{6}_\d{6})', stem).group(1)
        if scene in TUNNEL:
            continue
        if weather == '맑음' and hour in ('07', '16'):
            tag = 'clear'
        elif weather == '비' and hour in ('08', '13', '14'):
            tag = 'rain'
        else:
            continue
        gt = []
        for a in d['annotations']:
            g = GROUP_GT.get(a['class'])
            b = to_box(a) if g else None
            if b and (b[2]-b[0]) >= MIN_SIDE and (b[3]-b[1]) >= MIN_SIDE:
                gt.append((g, b))
        by_scene[(tag, scene)].append({'stem': stem, 'scene': scene, 'tag': tag, 'gt': gt})

items = []
for (tag, scene), lst in by_scene.items():
    lst = sorted(lst, key=lambda x: x['stem'])
    if tag == 'rain':
        idx = sorted(set(np.linspace(0, len(lst) - 1, RAIN_PER_SCENE).round().astype(int)))
        lst = [lst[i] for i in idx]
    items += lst

pd.DataFrame([{'file': it['stem'], 'tag': it['tag']} for it in items]).to_csv('/content/pick_list.csv', index=False)

cnt = Counter()
for it in items:
    for g, _ in it['gt']:
        cnt[(it['tag'], g)] += 1
print('쓸 사진 수:', dict(Counter(it['tag'] for it in items)))
print('장면 수:', dict(Counter(tag for (tag, _) in by_scene)))
print('정답 개수:', dict(cnt))
```

**출력 예시**

```
쓸 사진 수: {'rain': 570, 'clear': 560}
장면 수: {'rain': 38, 'clear': 14}
정답 개수: {('rain', '차량'): 1932, ('rain', '사람'): 273, ('clear', '차량'): 1986, ('clear', '사람'): 24}
```

실행 후 `pick_list.csv`를 PC로 내려받습니다.

### 3.2 사진 모으기 (VS Code, `pick2.py`)

내 PC에서 실행합니다. 압축을 푼 사진 폴더에서 `pick_list.csv`에 있는 사진만 `picked_clear`, `picked_rain` 폴더로 복사합니다. 경로 3줄은 본인 컴퓨터에 맞게 바꿉니다.

```python
import csv, os, shutil

IMG_ROOT = r'C:\Users\USER\Downloads'                # 사진 장면 폴더들이 있는 곳
LIST_CSV = r'C:\Users\USER\Downloads\pick_list.csv'  # 3.1에서 받은 파일
OUT_DIR  = r'C:\Users\USER\Desktop'

index = {}
for root, _, files in os.walk(IMG_ROOT):
    if os.path.basename(root) == 'camera':
        for fn in files:
            if fn.lower().endswith('.jpg'):
                index[fn] = os.path.join(root, fn)
print('찾은 전방 사진 수:', len(index))

missing = 0
with open(LIST_CSV, encoding='utf-8') as f:
    for row in csv.DictReader(f):
        jpg = row['file'] + '.jpg'
        dst = os.path.join(OUT_DIR, 'picked_' + row['tag'])
        os.makedirs(dst, exist_ok=True)
        if jpg in index:
            shutil.copy(index[jpg], os.path.join(dst, jpg))
        else:
            missing += 1
print('못 찾은 사진:', missing)
```

`못 찾은 사진: 0`이면 정상입니다. 생성된 두 폴더를 각각 zip으로 압축해 Colab에 업로드합니다.

### 3.3 YOLO 실행과 채점 (Colab)

사진 zip을 올린 뒤 실행합니다. YOLO가 찾은 차량과 사람을 정답 라벨과 비교해 맑음과 비의 점수를 계산합니다.

- 정답 박스와 YOLO 박스가 절반 이상 겹치면(IoU 0.5) 맞힌 것으로 셉니다.
- YOLO 신뢰도 0.25 이상만 인정합니다.
- 가로나 세로가 30픽셀 미만인 작은 정답 박스는 제외합니다.

```python
!pip install -q ultralytics
import glob, zipfile
from ultralytics import YOLO

for zp in glob.glob('/content/*.zip'):
    if 'VL' in os.path.basename(zp):
        continue
    with zipfile.ZipFile(zp) as zf:
        zf.extractall('/content/img')
index = {os.path.basename(p): p for p in glob.glob('/content/img/**/*.jpg', recursive=True)}
print('올라온 사진:', len(index))

model = YOLO('yolov8n.pt')
rows, missing = [], 0
for i, it in enumerate(items):
    path = index.get(it['stem'] + '.jpg')
    if not path:
        missing += 1
        continue
    r = model(path, verbose=False, conf=CONF)[0]
    dets = []
    for b in r.boxes:
        g = GROUP_YOLO.get(r.names[int(b.cls)])
        if g:
            dets.append((g, float(b.conf), b.xyxy[0].tolist()))
    for g in ('차량', '사람'):
        G = [b for gg, b in it['gt'] if gg == g]
        D = sorted([x for x in dets if x[0] == g], key=lambda x: -x[1])
        used, tp = set(), 0
        for _, _, box in D:
            best, bi = 0, None
            for k, gb in enumerate(G):
                if k in used:
                    continue
                v = iou(box, gb)
                if v > best:
                    best, bi = v, k
            if best >= IOU_T:
                used.add(bi)
                tp += 1
        rows.append({'file': it['stem'], 'scene': it['scene'], 'weather': it['tag'],
                     'group': g, 'gt': len(G), 'det': len(D), 'tp': tp})
    if (i + 1) % 100 == 0:
        print(i + 1, '/', len(items), '완료')

R = pd.DataFrame(rows)
R.to_csv('/content/scores_by_image.csv', index=False)
S = R.groupby(['weather', 'group'])[['gt', 'det', 'tp']].sum()
S['재현율'] = S['tp'] / S['gt']
S['정밀도'] = S['tp'] / S['det']
S['F1'] = 2 * S['재현율'] * S['정밀도'] / (S['재현율'] + S['정밀도'])
S.to_csv('/content/summary.csv')
print('못 찾은 사진:', missing)
print(S.round(3))
```

**출력 예시**

```
                 gt   det    tp    재현율    정밀도     F1
weather group
clear   사람       24    27     7  0.292  0.259  0.275
        차량     1986  1804  1372  0.691  0.761  0.724
rain    사람      273   354   210  0.769  0.593  0.670
        차량     1932  1490   796  0.412  0.534  0.465
```

### 3.4 장면별 확인과 그래프 (Colab)

몇 개 장면에 결과가 쏠렸는지 확인하고, 맑음과 비의 차량 성능을 막대그래프로 그립니다.

```python
V = R[R['group'] == '차량'].groupby(['weather', 'scene'])[['gt', 'tp']].sum()
V['재현율'] = V['tp'] / V['gt']
print(V.groupby('weather')['재현율'].describe().round(3))

clear_mean = V.loc['clear']['재현율'].mean()
share = (V.loc['rain']['재현율'] < clear_mean).mean()
print('맑음 평균보다 재현율이 낮은 비 장면 비율:', round(share, 2))

import matplotlib.pyplot as plt
car = S.xs('차량', level='group')
cols = ['재현율', '정밀도', 'F1']
x = range(3); w = 0.35
plt.bar([i - w/2 for i in x], [car.loc['clear', c] for c in cols], w, label='Clear')
plt.bar([i + w/2 for i in x], [car.loc['rain', c] for c in cols], w, label='Rain')
plt.xticks(x, ['Recall', 'Precision', 'F1']); plt.ylim(0, 1)
plt.title('Vehicle detection: Clear vs Rain'); plt.legend(); plt.show()
```

**출력 예시**

```
          count   mean    std    min    25%    50%    75%    max
weather
clear      14.0  0.724  0.171  0.401  0.663  0.763  0.853  0.932
rain       38.0  0.436  0.244  0.000  0.254  0.400  0.607  0.900
맑음 평균보다 재현율이 낮은 비 장면 비율: 0.84
```

### 3.5 재현율이 낮은 비 장면 확인 (Colab)

비 장면 중 재현율이 가장 낮은 6개의 사진을 직접 봅니다.

```python
worst = V.loc['rain'].sort_values('재현율').head(6)
print(worst.round(3))

import glob
from PIL import Image
fig, axes = plt.subplots(2, 3, figsize=(15, 6))
for ax, scene in zip(axes.flat, worst.index):
    f = sorted(glob.glob(f'/content/img/**/*{scene}*.jpg', recursive=True))[0]
    ax.imshow(Image.open(f))
    ax.set_title(f"{scene}  recall={worst.loc[scene, '재현율']:.2f}", fontsize=9)
    ax.axis('off')
plt.tight_layout(); plt.show()
```

---

## 4. 한계

- 맑음 장면이 14개뿐이라 결과가 흔들릴 수 있습니다.
- 맑음과 비의 촬영 장소가 달라 비의 영향만 따로 분리하기 어렵습니다.
- 비 라벨이어도 안개나 흐림에 가까운 사진이 섞여 있습니다.
- 채점 기준(겹침 0.5, 신뢰도 0.25, 작은 박스 제외)은 직접 정했고, 사전학습 YOLO를 그대로 사용했습니다.
- 사람은 맑음 정답이 24개뿐이라 비교하지 못했습니다.

---

## 5. 출처와 AI 활용

- **데이터 출처**: AI-Hub, 승용 자율주행차 악천후 데이터
- **모델**: Ultralytics YOLO (`yolov8n`)
- **AI 활용**: ChatGPT(주제 기획 정리), Claude(분석 코드 작성과 결과 해석 보조)

> 위 AI 활용 내용은 초안입니다. 실제로 사용한 범위에 맞게 고쳐 주세요.
