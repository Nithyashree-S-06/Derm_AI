# Audit exact and perceptual-hash duplicates across the clean DINOv2 splits.
from pathlib import Path
from collections import defaultdict
import hashlib
import pandas as pd
from PIL import Image
import imagehash

project_dir = Path.home() / "Desktop" / "Code"
data_dir = project_dir / "preprocessed_data"
split_files = {
    "train": data_dir / "dinov2_train_clean.csv",
    "validation": data_dir / "dinov2_val_clean.csv",
    "test": data_dir / "dinov2_test_clean.csv",
}

records = []

for split, csv_path in split_files.items():
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        path = Path(row["image_path"])
        if path.exists():
            records.append({
                "split": split,
                "label": str(row["label"]),
                "path": str(path),
            })

print("Images found:", len(records))

exact_groups = defaultdict(list)
perceptual_hashes = []

for i, record in enumerate(records):
    try:
        with Image.open(record["path"]) as image:
            rgb = image.convert("RGB")
            exact_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            perceptual_hash = imagehash.phash(rgb.resize((256, 256)))

        exact_groups[exact_hash].append(record)
        perceptual_hashes.append({
            **record,
            "phash": perceptual_hash,
        })
    except Exception as exc:
        print("Could not read:", record["path"], "|", exc)

exact_cross_split = sum(
    len(group)
    for group in exact_groups.values()
    if len({item["split"] for item in group}) > 1
)

phash_cross_split = 0
for i, first in enumerate(perceptual_hashes):
    for second in perceptual_hashes[i + 1:]:
        if first["split"] != second["split"] and first["phash"] - second["phash"] <= 4:
            phash_cross_split += 1

print("Exact duplicate records crossing splits:", exact_cross_split)
print("Near-duplicate pairs flagged across splits:", phash_cross_split)

output_path = data_dir / "image_duplicate_audit.csv"
pd.DataFrame(perceptual_hashes).to_csv(output_path, index=False)
print("Audit details saved to:", output_path)