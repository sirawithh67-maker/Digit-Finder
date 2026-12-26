import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MODEL = ROOT / "models" / "best.onnx"
SIZE = 224
CLASSES = tuple("0123456789")
MAX_UPLOAD_MB = 4 if os.environ.get("VERCEL") == "1" else 10
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_PIXELS = 20_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


class Detection(BaseModel):
    box: tuple[float, float, float, float] = Field(description="[x1, y1, x2, y2] in oriented image pixels")
    class_name: str = Field(serialization_alias="class")
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL.is_file():
        raise RuntimeError("models/best.onnx is missing. Run python train.py first.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    app.state.model = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    yield


app = FastAPI(title="Digit Finder API", version="1.0.0", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "model": "YOLO11n", "classes": CLASSES, "max_upload_mb": MAX_UPLOAD_MB}


def detect(image: Image.Image, model: ort.InferenceSession, confidence: float) -> list[Detection]:
    width, height = image.size
    scale = SIZE / max(width, height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    left = (SIZE - resized_width) // 2
    top = (SIZE - resized_height) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(image.resize((resized_width, resized_height), Image.Resampling.BILINEAR), (left, top))
    tensor = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
    rows = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    detections = []
    for x1, y1, x2, y2, score, label in rows[rows[:, 4] >= confidence]:
        box = (max(0, (x1 - left) / scale), max(0, (y1 - top) / scale),
               min(width, (x2 - left) / scale), min(height, (y2 - top) / scale))
        if box[0] < box[2] and box[1] < box[3]:
            detections.append(Detection(box=box, class_name=CLASSES[int(label)], confidence=score))
    return detections


@app.post("/predict", response_model=list[Detection])
def predict(
    file: UploadFile = File(..., description=f"JPEG, PNG or WebP image, up to {MAX_UPLOAD_MB} MiB"),
    conf: float = Query(default=0.35, ge=0.05, le=0.95),
):
    contents = file.file.read(MAX_BYTES + 1)
    if len(contents) > MAX_BYTES:
        raise HTTPException(413, f"ไฟล์ภาพต้องมีขนาดไม่เกิน {MAX_UPLOAD_MB} MB")

    try:
        with Image.open(BytesIO(contents), formats=FORMATS) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "ภาพต้องมีความละเอียดไม่เกิน 20 ล้านพิกเซล")
            oriented = ImageOps.exif_transpose(source)
            if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                image = Image.alpha_composite(white, rgba).convert("RGB")
            else:
                image = oriented.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "ภาพต้องมีความละเอียดไม่เกิน 20 ล้านพิกเซล") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(415, "เปิดภาพไม่ได้ กรุณาใช้ไฟล์ JPEG, PNG หรือ WebP") from exc

    return detect(image, app.state.model, conf)
