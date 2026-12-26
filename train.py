import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from ultralytics import YOLO, settings

SIZE = 224
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
SPLIT_COUNTS = {"train": 640, "val": 120, "test": 120}


def compose_image(images, targets, pool, rng):
    dark = rng.random() < 0.25
    paper = rng.integers(15, 48) if dark else rng.integers(215, 254)
    ink = rng.integers(210, 256) if dark else rng.integers(0, 46)
    canvas = rng.normal(paper, 3, (SIZE, SIZE)).astype(np.float32)
    lines = []
    count = int(rng.integers(1, 7))
    slots = rng.choice(9, count, replace=False)
    samples = rng.choice(pool, count, replace=False)
    for slot, sample in zip(slots, samples):
        glyph = Image.fromarray(np.uint8(images[sample] * (255 / 16)))
        glyph = glyph.crop(glyph.getbbox())
        height = int(rng.integers(34, 58))
        width = max(12, min(52, round(height * glyph.width / glyph.height * rng.uniform(0.83, 1.12))))
        glyph = glyph.resize((width, height), Image.Resampling.BICUBIC)
        glyph = glyph.rotate(float(rng.uniform(-17, 17)), Image.Resampling.BICUBIC, expand=True)
        glyph = glyph.crop(glyph.point(lambda value: 255 if value > 28 else 0).getbbox())
        col, row = int(slot % 3), int(slot // 3)
        x = 4 + col * 72 + int(rng.integers(0, 68 - glyph.width))
        y = 4 + row * 72 + int(rng.integers(0, 68 - glyph.height))
        mask = np.asarray(glyph, dtype=np.float32) / 255
        region = canvas[y:y + glyph.height, x:x + glyph.width]
        region[:] = region * (1 - mask) + ink * mask
        box = ((x + glyph.width / 2) / SIZE, (y + glyph.height / 2) / SIZE,
               glyph.width / SIZE, glyph.height / SIZE)
        lines.append(f"{targets[sample]} " + " ".join(f"{coordinate:.6f}" for coordinate in box))

    image = Image.fromarray(np.uint8(canvas.clip(0, 255))).convert("RGB")
    return image, "\n".join(lines) + "\n"


def prepare_data():
    digits = load_digits()
    indexes = np.arange(len(digits.target))
    train, held_out = train_test_split(indexes, test_size=0.30, random_state=42, stratify=digits.target)
    val, test = train_test_split(held_out, test_size=0.5, random_state=43, stratify=digits.target[held_out])
    pools = {"train": train, "val": val, "test": test}
    rng = np.random.default_rng(2026)
    for split, count in SPLIT_COUNTS.items():
        images_dir = DATASET / "images" / split
        labels_dir = DATASET / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, label = compose_image(digits.images, digits.target, pools[split], rng)
            name = f"{split}_{index:04d}"
            image.save(images_dir / f"{name}.jpg", quality=94)
            (labels_dir / f"{name}.txt").write_text(label, encoding="utf-8")

    data_yaml = DATASET / "data.yaml"
    config = {split: f"images/{split}" for split in SPLIT_COUNTS}
    config["names"] = {digit: str(digit) for digit in range(10)}
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    samples_dir = ROOT / "web" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for number, index in enumerate((1, 7, 12), start=1):
        shutil.copyfile(DATASET / "images" / "test" / f"test_{index:04d}.jpg", samples_dir / f"{number}.jpg")
    return data_yaml


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11 to detect handwritten digits.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    settings.update({"sync": False})
    data_yaml = prepare_data()
    MODELS.mkdir(exist_ok=True)
    base = MODELS / "yolo11n.pt"
    model = YOLO(str(base))
    model.train(
        data=str(data_yaml), project=str(ROOT / "runs"), name="digits",
        imgsz=SIZE, epochs=args.epochs, batch=args.batch, device=args.device,
        workers=0, amp=False, seed=42, cache="ram", plots=False, optimizer="AdamW",
        cos_lr=True, lr0=0.002, mosaic=0.0, fliplr=0.0, translate=0.08,
        scale=0.15, hsv_h=0.0, hsv_s=0.0, hsv_v=0.12,
    )
    checkpoint = model.trainer.best
    metrics = YOLO(str(checkpoint)).val(
        data=str(data_yaml), split="test", project=str(ROOT / "runs"), name="test",
        imgsz=SIZE, batch=args.batch, device=args.device, workers=0, plots=False,
    )
    report = {
        "images": SPLIT_COUNTS,
        "epochs": args.epochs,
        "image_size": SIZE,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
    }
    exported = Path(YOLO(str(checkpoint)).export(
        format="onnx", imgsz=SIZE, opset=17, simplify=False,
        nms=True, conf=0.05, iou=0.7, device="cpu",
    ))
    for artifact in (checkpoint, exported):
        temporary = MODELS / f"{artifact.name}.tmp"
        shutil.copyfile(artifact, temporary)
        temporary.replace(MODELS / artifact.name)
    (MODELS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
