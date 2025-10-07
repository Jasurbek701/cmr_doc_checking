import os, shutil, glob
from pathlib import Path
import random

random.seed(42)

# Set source folders
SRC_POS = "/app/cmr"        # folder with 5000 positive images
SRC_NEG = "/app/noncmr"    # folder with 2000 negative images



# Destination dataset layout
DST = "dataset"
IMG_ROOT = os.path.join(DST, "images")
LABEL_ROOT = os.path.join(DST, "labels")

# Create folders
for split in ["train","val","test"]:
    os.makedirs(os.path.join(IMG_ROOT, split), exist_ok=True)
    os.makedirs(os.path.join(LABEL_ROOT, split), exist_ok=True)

# Helper: collect images from a source dir (any extension)
def list_images(src):
    exts = ("*.jpg","*.jpeg","*.JPG","*.JPEG","*.png","*.PNG")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(src, e)) 
    return sorted(files)
 

print("Found POS:", len(list_images(SRC_POS)))
print("Found NEG:", len(list_images(SRC_NEG)))

# Normalize extension to lowercase .jpg and copy to a temp folder
TMP = "tmp_all_imgs"
os.makedirs(TMP, exist_ok=True)
cnt = 0   

# Copy positives, prefix with pos_
for f in list_images(SRC_POS):
    cnt += 1
    dst = os.path.join(TMP, f"pos_{cnt:06d}.jpg")
    shutil.copy2(f, dst)

# Copy negatives, prefix neg_
cnt = 0
for f in list_images(SRC_NEG):
    cnt += 1
    dst = os.path.join(TMP, f"neg_{cnt:06d}.jpg")
    shutil.copy2(f, dst)

# Build list and split: stratified by pos/neg using filename prefix
all_imgs = sorted(glob.glob(os.path.join(TMP,"*.jpg")))
pos = [p for p in all_imgs if "/pos_" in p.replace("\\","/")]
neg = [p for p in all_imgs if "/neg_" in p.replace("\\","/")]

# Split each group: test 20% overall, then val 10% of remaining
def split_group(group):
    n = len(group)
    n_test = int(n * 0.20)
    test = group[:n_test]
    remaining = group[n_test:]
    n_val = int(len(remaining) * 0.10)
    val = remaining[:n_val]
    train = remaining[n_val:]
    return train, val, test

pos_train, pos_val, pos_test = split_group(pos)
neg_train, neg_val, neg_test = split_group(neg)

# Copy files into dataset/images/{train,val,test}
def copy_list(lst, split):
    for p in lst:
        shutil.copy2(p, os.path.join(IMG_ROOT, split, os.path.basename(p)))

copy_list(pos_train, "train"); copy_list(pos_val, "val"); copy_list(pos_test, "test")
copy_list(neg_train, "train"); copy_list(neg_val, "val"); copy_list(neg_test, "test")

# Create empty label files for negatives
def create_empty_labels_for_negatives(split):
    img_dir = os.path.join(IMG_ROOT, split)
    lbl_dir = os.path.join(LABEL_ROOT, split)
    for p in glob.glob(os.path.join(img_dir,"neg_*.jpg")):
        name = os.path.splitext(os.path.basename(p))[0] + ".txt"
        open(os.path.join(lbl_dir, name), "w").close()

for s in ["train","val","test"]:
    create_empty_labels_for_negatives(s)

print("✅ Done. Dataset placed in 'dataset/images/{train,val,test}' and labels in 'dataset/labels/{train,val,test}'.")
print("Now annotate seals (class 0) for POSITIVE images in labels/train & labels/val; negatives already have empty labels.")