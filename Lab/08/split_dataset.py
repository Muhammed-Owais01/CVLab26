"""Split train/ (YOLO format) 80/20 into data/train and data/test, and write
keras-frcnn 'simple' annotation files: filepath,x1,y1,x2,y2,class_name"""
import os, random, shutil
import cv2

SRC = 'train'
DST = 'data'
TEST_RATIO = 0.2
random.seed(42)

classes = open(os.path.join(SRC, 'labels', 'classes.txt')).read().split()
images = sorted(os.listdir(os.path.join(SRC, 'images')))
random.shuffle(images)
n_test = int(len(images) * TEST_RATIO)
splits = {'test': images[:n_test], 'train': images[n_test:]}

for split, files in splits.items():
    img_dir = os.path.join(DST, split, 'images')
    lbl_dir = os.path.join(DST, split, 'labels')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    lines = []
    for img in files:
        stem = os.path.splitext(img)[0]
        src_img = os.path.join(SRC, 'images', img)
        src_lbl = os.path.join(SRC, 'labels', stem + '.txt')
        dst_img = os.path.abspath(os.path.join(img_dir, img))
        shutil.copy(src_img, dst_img)
        if not os.path.exists(src_lbl):
            continue  # no boxes -> simple parser can't represent it
        shutil.copy(src_lbl, lbl_dir)
        h, w = cv2.imread(src_img).shape[:2]
        for row in open(src_lbl).read().splitlines():
            if not row.strip():
                continue
            c, cx, cy, bw, bh = row.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            x1, y1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
            x2, y2 = min(w - 1, int(cx + bw / 2)), min(h - 1, int(cy + bh / 2))
            if x2 > x1 and y2 > y1:
                lines.append(f'{dst_img},{x1},{y1},{x2},{y2},{classes[int(c)]}')
    with open(os.path.join(DST, f'{split}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{split}: {len(files)} images, {len(lines)} boxes -> {DST}/{split}.txt')
