import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ================= CONFIG =================
MURA_ROOT = "MURA-v1.1"
OUTPUT_DIR = "processed_dataset"
TEST_SIZE = 0.2
RANDOM_STATE = 42

BONES = [
    "ELBOW", "FINGER", "FOREARM",
    "HAND", "HUMERUS", "SHOULDER", "WRIST"
]

# ================= CREATE DIRS =================
for split in ["train", "test"]:
    for bone in BONES:
        for cond in ["normal", "fracture"]:
            os.makedirs(
                os.path.join(OUTPUT_DIR, split, f"{bone}_{cond}"),
                exist_ok=True
            )

# ================= LOAD CSVs =================
train_csv = pd.read_csv(os.path.join(MURA_ROOT, "train_image_paths.csv"), header=None)
valid_csv = pd.read_csv(os.path.join(MURA_ROOT, "valid_image_paths.csv"), header=None)

paths = pd.concat([train_csv, valid_csv], ignore_index=True)
paths.columns = ["path"]

# ================= PARSE LABELS =================
data = []

for p in paths["path"]:
    p = p.replace("/", os.sep)
    parts = p.split(os.sep)

    bone = parts[2].replace("XR_", "")
    if bone not in BONES:
        continue

    label = "fracture" if "positive" in parts[4] else "normal"

    if os.path.exists(p):
        data.append({
            "path": p,
            "class": f"{bone}_{label}"
        })

df = pd.DataFrame(data)

print("TOTAL IMAGES:", len(df))
print(df["class"].value_counts())

# ================= SPLIT =================
train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    stratify=df["class"],
    random_state=RANDOM_STATE
)

print("TRAIN SIZE:", len(train_df))
print("TEST SIZE:", len(test_df))

# ================= COPY =================
def copy_images(df, split):
    copied = 0
    for _, row in tqdm(df.iterrows(), total=len(df)):
        src = row["path"]

        # make filename unique
        parts = src.split(os.sep)
        patient = parts[-4]
        study = parts[-3]
        img = parts[-1]

        new_name = f"{patient}_{study}_{img}"

        dst = os.path.join(
            OUTPUT_DIR,
            split,
            row["class"],
            new_name
        )

        shutil.copy(src, dst)
        copied += 1

    print(f"{split.upper()} COPIED:", copied)

copy_images(train_df, "train")
copy_images(test_df, "test")

print("✅ FULL DATASET CREATED SUCCESSFULLY")
