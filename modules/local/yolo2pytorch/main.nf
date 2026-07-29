process YOLO2PYTORCH {
    label 'process_single'

    container "oras://community.wave.seqera.io/library/opencv:5.0.0--779ec9ef6c78d7f9"
    conda "${moduleDir}/environment.yml"

    input:
    tuple path(dataset), val(classes)

    output:
    tuple path("dataset_pt"), val(classes), emit: dataset_pt
    // tuple val("${task.process}"), val('yolo2pytorch'), eval("yolo2pytorch --version"), topic: versions, emit: versions_yolo2pytorch

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def classesJson = groovy.json.JsonOutput.toJson(classes)
    """
python <<'EOF'
from pathlib import Path
import cv2
import json

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

classes_list = json.loads('${classesJson}')
print(classes_list)

def convert_split(image_dir, label_dir, output_dir, split):
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    count = 0
    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        h, w = image.shape[:2]

        with open(label_path) as f:
            labels = [
                x.strip()
                for x in f
                if x.strip()
            ]
        crop_id = 0
        for label in labels:
            parts = label.split()
            if len(parts) != 5:
                continue
            cls_index = int(parts[0])
            cls = classes_list[cls_index]
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])

            # convert normalized YOLO values to pixels
            x1 = int((xc - bw/2) * w)
            y1 = int((yc - bh/2) * h)
            x2 = int((xc + bw/2) * w)
            y2 = int((yc + bh/2) * h)

            # bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            
            crop = image[y1:y2, x1:x2]
            class_dir = (
                Path(output_dir)
                / split
                / str(cls)
            )
            class_dir.mkdir(
                parents=True,
                exist_ok=True
            )
            outfile = (
                class_dir /
                f"{image_path.stem}_{crop_id}.jpg"
            )
            cv2.imwrite(str(outfile), crop)
            crop_id += 1
            count += 1
    print(f"{split}: created {count} crops")

# Run conversions
convert_split("dataset/train/images", "dataset/train/labels", "dataset_pt", "train")
convert_split("dataset/val/images", "dataset/val/labels", "dataset_pt", "val")

EOF
    """

    stub:
    def args = task.ext.args ?: ''
    """
    mkdir -p dataset_pt/train dataset_pt/val
    """
}
