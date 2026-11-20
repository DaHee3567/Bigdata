import csv, os, shutil

IMG_ROOT = r'C:\Users\USER\Downloads'                # 사진 장면 폴더들이 있는 곳
LIST_CSV = r'C:\Users\USER\Downloads\pick_list.csv'  # 방금 받은 파일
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