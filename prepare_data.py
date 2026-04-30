"""
Merges TACO (COCO format) + Roboflow YOLO datasets and remaps all classes
to 6 broad categories: Plastic, Glass, Metal, Paper/Cardboard, Organic, Other.
"""
import json
import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── Broad class definitions ──────────────────────────────────────────────────
BROAD_CLASSES = {
    0: "Plastic",
    1: "Glass",
    2: "Metal",
    3: "Paper/Cardboard",
    4: "Organic",
    5: "Other",
}

# ── TACO (60 classes) → broad class index ────────────────────────────────────
TACO_REMAP = {
    0:  2,  # Aluminium foil        → Metal
    1:  5,  # Battery               → Other
    2:  2,  # Aluminium blister pack→ Metal
    3:  0,  # Carded blister pack   → Plastic
    4:  0,  # Other plastic bottle  → Plastic
    5:  0,  # Clear plastic bottle  → Plastic
    6:  1,  # Glass bottle          → Glass
    7:  0,  # Plastic bottle cap    → Plastic
    8:  2,  # Metal bottle cap      → Metal
    9:  1,  # Broken glass          → Glass
    10: 2,  # Food Can              → Metal
    11: 2,  # Aerosol               → Metal
    12: 2,  # Drink can             → Metal
    13: 3,  # Toilet tube           → Paper/Cardboard
    14: 3,  # Other carton          → Paper/Cardboard
    15: 3,  # Egg carton            → Paper/Cardboard
    16: 3,  # Drink carton          → Paper/Cardboard
    17: 3,  # Corrugated carton     → Paper/Cardboard
    18: 3,  # Meal carton           → Paper/Cardboard
    19: 3,  # Pizza box             → Paper/Cardboard
    20: 3,  # Paper cup             → Paper/Cardboard
    21: 0,  # Disposable plastic cup→ Plastic
    22: 5,  # Foam cup              → Other
    23: 1,  # Glass cup             → Glass
    24: 0,  # Other plastic cup     → Plastic
    25: 4,  # Food waste            → Organic
    26: 1,  # Glass jar             → Glass
    27: 0,  # Plastic lid           → Plastic
    28: 2,  # Metal lid             → Metal
    29: 0,  # Other plastic         → Plastic
    30: 3,  # Magazine paper        → Paper/Cardboard
    31: 3,  # Tissues               → Paper/Cardboard
    32: 3,  # Wrapping paper        → Paper/Cardboard
    33: 3,  # Normal paper          → Paper/Cardboard
    34: 3,  # Paper bag             → Paper/Cardboard
    35: 0,  # Plastified paper bag  → Plastic
    36: 0,  # Plastic film          → Plastic
    37: 0,  # Six pack rings        → Plastic
    38: 0,  # Garbage bag           → Plastic
    39: 0,  # Other plastic wrapper → Plastic
    40: 0,  # Single-use carrier bag→ Plastic
    41: 0,  # Polypropylene bag     → Plastic
    42: 0,  # Crisp packet          → Plastic
    43: 0,  # Spread tub            → Plastic
    44: 0,  # Tupperware            → Plastic
    45: 0,  # Disposable food cont. → Plastic
    46: 5,  # Foam food container   → Other
    47: 0,  # Other plastic cont.   → Plastic
    48: 0,  # Plastic gloves        → Plastic
    49: 0,  # Plastic utensils      → Plastic
    50: 2,  # Pop tab               → Metal
    51: 5,  # Rope & strings        → Other
    52: 2,  # Scrap metal           → Metal
    53: 5,  # Shoe                  → Other
    54: 0,  # Squeezable tube       → Plastic
    55: 0,  # Plastic straw         → Plastic
    56: 3,  # Paper straw           → Paper/Cardboard
    57: 5,  # Styrofoam piece       → Other
    58: 5,  # Unlabeled litter      → Other
    59: 5,  # Cigarette             → Other
}

# ── Keyword-based remapper for Roboflow class names ──────────────────────────
PLASTIC_KW  = {"plastic", "bottle cap", "film", "bag", "wrapper", "carrier",
               "polypropylene", "crisp", "tub", "tupperware", "container",
               "glove", "utensil", "straw", "lid", "disposable", "pet",
               "nylon", "cup", "blister", "carded"}
GLASS_KW    = {"glass", "jar"}
METAL_KW    = {"metal", "aluminium", "aluminum", "foil", "can", "aerosol",
               "tin", "steel", "iron", "copper", "pop tab"}
PAPER_KW    = {"paper", "cardboard", "carton", "tissue", "magazine",
               "box", "card", "newspaper"}
ORGANIC_KW  = {"food", "organic", "waste", "compost", "vegetable", "fruit"}

def name_to_broad(name: str) -> int:
    n = name.lower()
    if any(k in n for k in ORGANIC_KW):
        return 4
    if any(k in n for k in GLASS_KW):
        return 1
    if any(k in n for k in METAL_KW):
        return 2
    if any(k in n for k in PAPER_KW):
        return 3
    if any(k in n for k in PLASTIC_KW):
        return 0
    return 5  # Other


# ── TACO (COCO JSON → YOLO) ──────────────────────────────────────────────────
def load_taco(coco_path: Path, images_src_dir: Path) -> list[dict]:
    """Returns list of {image_path, annotations: [(broad_cls, cx, cy, w, h)]}"""
    with open(coco_path) as f:
        coco = json.load(f)

    categories = {cat["id"]: i for i, cat in enumerate(coco["categories"])}
    images = {img["id"]: img for img in coco["images"]}

    img_annots: dict = {}
    for ann in coco["annotations"]:
        img_annots.setdefault(ann["image_id"], []).append(ann)

    samples = []
    for img_id, img in images.items():
        src = images_src_dir / img["file_name"]
        if not src.exists():
            continue
        w_img, h_img = img["width"], img["height"]
        boxes = []
        for ann in img_annots.get(img_id, []):
            taco_cls = categories[ann["category_id"]]
            broad_cls = TACO_REMAP.get(taco_cls, 5)
            x, y, w, h = ann["bbox"]
            boxes.append((broad_cls,
                          (x + w / 2) / w_img,
                          (y + h / 2) / h_img,
                          w / w_img,
                          h / h_img))
        samples.append({"image_path": src, "annotations": boxes})
    return samples


# ── Roboflow (YOLO format) ────────────────────────────────────────────────────
def load_roboflow(dataset_dir: Path) -> list[dict]:
    """Reads a Roboflow YOLOv8 export and remaps classes to broad categories."""
    import yaml
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        print(f"  Skipping {dataset_dir} — no data.yaml found")
        return []

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)

    # Build per-dataset remap: original_id → broad_id
    orig_names = meta.get("names", {})
    if isinstance(orig_names, list):
        orig_names = {i: n for i, n in enumerate(orig_names)}
    id_remap = {i: name_to_broad(n) for i, n in orig_names.items()}

    samples = []
    for split in ("train", "valid", "val", "test"):
        images_dir = dataset_dir / split / "images"
        labels_dir = dataset_dir / split / "labels"
        if not images_dir.exists():
            continue
        for img_path in images_dir.iterdir():
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_path = labels_dir / (img_path.stem + ".txt")
            boxes = []
            if label_path.exists():
                for line in label_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    orig_cls = int(parts[0])
                    broad_cls = id_remap.get(orig_cls, 5)
                    boxes.append((broad_cls, float(parts[1]),
                                  float(parts[2]), float(parts[3]),
                                  float(parts[4])))
            samples.append({"image_path": img_path, "annotations": boxes})
    return samples


# ── Write split to disk ───────────────────────────────────────────────────────
def write_split(samples: list[dict], split: str, output_dir: Path, offset: int) -> int:
    images_out = output_dir / "images" / split
    labels_out = output_dir / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    for i, sample in enumerate(samples):
        uid = offset + i
        ext = Path(sample["image_path"]).suffix
        shutil.copy(sample["image_path"], images_out / f"{uid}{ext}")
        with open(labels_out / f"{uid}.txt", "w") as f:
            for cls, cx, cy, w, h in sample["annotations"]:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return offset + len(samples)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    output_dir = Path("dataset")

    # Collect all samples
    all_samples: list[dict] = []

    # 1. TACO
    taco_root = Path(r"C:\Users\Pined\.cache\kagglehub\datasets\kneroma\tacotrashdataset\versions\3")
    if (taco_root / "data" / "annotations.json").exists():
        print("Loading TACO...")
        taco = load_taco(taco_root / "data" / "annotations.json", taco_root / "data")
        print(f"  {len(taco)} images from TACO")
        all_samples.extend(taco)
    else:
        print("TACO not found — run download_dataset.py first")

    # 2. Roboflow datasets
    rf_root = Path("roboflow_datasets")
    if rf_root.exists():
        for ds_dir in sorted(rf_root.iterdir()):
            if ds_dir.is_dir():
                print(f"Loading Roboflow dataset: {ds_dir.name}...")
                samples = load_roboflow(ds_dir)
                print(f"  {len(samples)} images from {ds_dir.name}")
                all_samples.extend(samples)
    else:
        print("No Roboflow datasets found — run download_roboflow.py to add more data")

    print(f"\nTotal samples: {len(all_samples)}")

    # Train / val split
    train_samples, val_samples = train_test_split(
        all_samples, test_size=0.2, random_state=42
    )
    print(f"Train: {len(train_samples)}  Val: {len(val_samples)}")

    # Write to disk
    print("Writing dataset...")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    offset = write_split(train_samples, "train", output_dir, 0)
    write_split(val_samples, "val", output_dir, offset)

    # Write data.yaml
    yaml_lines = [
        f"path: {output_dir.absolute()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(BROAD_CLASSES)}",
        "names:",
    ]
    for i, name in BROAD_CLASSES.items():
        yaml_lines.append(f"  {i}: {name}")

    (output_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    print(f"\nDataset written to {output_dir.absolute()}")
    print("Classes:", list(BROAD_CLASSES.values()))
