
from pathlib import Path
import shutil

image_dir = Path("testdata")
label_dir = Path("yolo_dataset/labels")
base = Path("yolo_dataset")

# PCB designs assigned to training
train_groups = [
    # Original Design 1
    [
        "reference", "missing_c1", "missing_d1",
        "missing_l1", "missing_l2", "missing_screw",
        "missing_u1", "missing_u2", "missing_xtal",
        "ok_bright", "ok_dark", "ok_noisy", "ok_shifted"
    ],

    # Original Design 2
    [
        "reference2",
        "Screenshot 2026-12-03 142731",
        "Screenshot 2026-12-03 142740"
    ],

    # Original Design 3
    [
        "photo-2", "ref2", "rem21 - Copy",
        "rem21", "rem22", "rem23"
    ],

    # New individual designs
    [
        "14", "17", "18", "19", "20",
        "21", "22",
        "part2.1", "part2.2", "part2.3",
        "part2.4", "part2.5", "part2.6",
        "part7", "part8"
    ],

    # Same PCB design
    ["15", "16"]
]

# PCB designs assigned to validation
val_groups = [
    # Original Design 4
    ["ref3", "ref4", "ref5", "ref6"],

    # Same PCB design
    ["part10", "part12", "part13"],

    # Same PCB design
    ["part9", "part11"],

    # Same PCB design
    ["24", "25"]
]

extensions = [".jpg", ".jpeg", ".png", ".webp"]

# Check that no image is assigned twice
train_names = [name for group in train_groups for name in group]
val_names = [name for group in val_groups for name in group]

if set(train_names) & set(val_names):
    raise ValueError("An image appears in both train and validation!")

all_names = train_names + val_names

if len(all_names) != 50 or len(set(all_names)) != 50:
    raise ValueError(
        f"Expected 50 unique PCB images, found {len(set(all_names))}"
    )

# Copy images and labels
for split, names in [
    ("train", train_names),
    ("val", val_names)
]:
    image_out = base / "images" / split
    label_out = base / "labels" / split

    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for name in names:
        matches = [
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.stem == name
            and p.suffix.lower() in extensions
        ]

        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one image for {name}, found {len(matches)}"
            )

        image = matches[0]
        label = label_dir / f"{name}.txt"

        if not label.exists():
            raise FileNotFoundError(f"Label missing: {label}")

        shutil.copy2(image, image_out / image.name)
        shutil.copy2(label, label_out / label.name)

    print(f"{split}: {len(names)} images copied")

print("\nDataset organization completed!")
print("Total images:", len(all_names))
