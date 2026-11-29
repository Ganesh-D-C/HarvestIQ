from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

base = Path("data/disease_images")
output = Path("data/disease_images_clean")

if output.exists():
    raise SystemExit("Cleaned folder already exists. Stopping to protect existing files.")

seen = defaultdict(list)

for split in ["train", "test"]:
    for f in (base / split).rglob("*"):
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            seen[h].append(f)

duplicate_hashes = {h for h, files in seen.items() if len(files) > 1}

for split in ["train", "test"]:
    source = base / split
    destination = output / split

    for f in source.rglob("*"):
        if not f.is_file():
            continue

        if f.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        h = hashlib.sha256(f.read_bytes()).hexdigest()

        if h in duplicate_hashes:
            continue

        target = destination / f.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)

print("CLEANED DATASET CREATED")
for split in ["train", "test"]:
    count = sum(1 for f in (output / split).rglob("*") if f.is_file())
    print(f"{split.upper()} IMAGES: {count}")

print("TOTAL DUPLICATE GROUPS EXCLUDED:", len(duplicate_hashes))
print("ORIGINAL DATASET PRESERVED:", base.exists())
