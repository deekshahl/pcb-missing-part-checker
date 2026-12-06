
import xml.etree.ElementTree as ET
from pathlib import Path

ANNOTATIONS = Path("annotations")
IMAGES = Path("testdata")
OUTPUT = Path("yolo_dataset/labels")

OUTPUT.mkdir(parents=True, exist_ok=True)

# Fixed class order for all PCB annotations
classes = [
    "C2",
    "IC",
    "XTAL",
    "capacitor",
    "diode",
    "push_button",
    "screw"
]

class_to_id = {name: i for i, name in enumerate(classes)}

# Old LabelImg TXT IDs -> new PCB class IDs
old_to_new = {
    18: 1,  # IC
    20: 3,  # capacitor
    21: 6,  # screw
    23: 0,  # C2
    24: 4   # diode
}

# Convert XML annotations
xml_count = 0

for xml_file in ANNOTATIONS.glob("*.xml"):
    root = ET.parse(xml_file).getroot()

    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))

    lines = []

    for obj in root.findall("object"):
        name = obj.findtext("name")

        if name and name.upper() == "SCREW":
            name = "screw"

        if name not in class_to_id:
            raise ValueError(
                f"Unknown class '{name}' in {xml_file.name}"
            )

        box = obj.find("bndbox")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        class_id = class_to_id[name]

        lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    (OUTPUT / f"{xml_file.stem}.txt").write_text(
        "\n".join(lines)
    )
    xml_count += 1

# Convert only the 11 new numeric TXT annotations
txt_files = [
    ANNOTATIONS / f"{number}.txt"
    for number in range(14, 23)
] + [
    ANNOTATIONS / "24.txt",
    ANNOTATIONS / "25.txt"
]

txt_count = 0

for txt_file in txt_files:
    if not txt_file.exists():
        raise FileNotFoundError(f"Missing annotation: {txt_file}")

    image_matches = [
        p for p in IMAGES.iterdir()
        if p.is_file() and p.stem == txt_file.stem
    ]

    if len(image_matches) != 1:
        raise ValueError(
            f"Expected one matching image for {txt_file.name}, "
            f"found {len(image_matches)}"
        )

    lines = []

    for line_number, line in enumerate(
        txt_file.read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid line {line_number} in {txt_file.name}"
            )

        old_id = int(parts[0])

        if old_id not in old_to_new:
            raise ValueError(
                f"Unknown old class ID {old_id} "
                f"in {txt_file.name}, line {line_number}"
            )

        new_id = old_to_new[old_id]
        values = [float(x) for x in parts[1:]]

        if not all(0 <= x <= 1 for x in values):
            raise ValueError(
                f"Invalid YOLO coordinates in "
                f"{txt_file.name}, line {line_number}"
            )

        lines.append(
            f"{new_id} " + " ".join(f"{x:.6f}" for x in values)
        )

    (OUTPUT / f"{txt_file.stem}.txt").write_text(
        "\n".join(lines)
    )
    txt_count += 1

# Save the final class names
(Path("yolo_dataset") / "classes.txt").write_text(
    "\n".join(classes)
)

print("Label preparation completed!")
print("XML files converted:", xml_count)
print("New TXT files converted:", txt_count)
print("Total annotation files:", xml_count + txt_count)
print("Classes:", classes)

