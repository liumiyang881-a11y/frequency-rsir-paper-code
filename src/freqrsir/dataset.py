from __future__ import print_function

import os
import random
from collections import Counter


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def infer_display_name(image_name):
    stem = os.path.splitext(os.path.basename(image_name))[0]
    parts = stem.split("_")
    if len(parts) > 1 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return parts[0]


def scan_dataset(dataset_dir, max_per_class=0, seed=42):
    rng = random.Random(seed)
    records = []
    class_dirs = []
    for name in sorted(os.listdir(dataset_dir)):
        full = os.path.join(dataset_dir, name)
        if os.path.isdir(full):
            class_dirs.append((name, full))

    for class_index, (class_id, class_path) in enumerate(class_dirs):
        files = []
        for name in sorted(os.listdir(class_path)):
            if name.lower().endswith(IMAGE_EXTENSIONS):
                files.append(os.path.join(class_path, name))
        if max_per_class and max_per_class > 0 and len(files) > max_per_class:
            files = sorted(rng.sample(files, max_per_class))
        display_counts = Counter(infer_display_name(os.path.basename(p)) for p in files)
        display_name = display_counts.most_common(1)[0][0] if display_counts else class_id
        for path in files:
            records.append(
                {
                    "path": path,
                    "file": os.path.basename(path),
                    "class_id": class_id,
                    "class_index": class_index,
                    "class_name": display_name,
                }
            )
    return records

