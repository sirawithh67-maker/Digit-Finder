import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")

from ultralytics import YOLO

WEB = ROOT / "web"
MODEL = ROOT / "models" / "best.pt"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


class Detection(BaseModel):
    box: tuple[float, float, float, float] = Field(description="[x1, y1, x2, y2] in oriented image pixels")
    class_name: str = Field(serialization_alias="class")
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL.is_file():
        raise RuntimeError("models/best.pt is missing. Run python train.py first.")
    app.state.model = YOLO(str(MODEL))
    app.state.predict_lock = Lock()
    yield


app = FastAPI(title="Digit Finder API", version="1.0.0", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "model": "YOLO11n", "classes": list(app.state.model.names.values())}


@app.post("/predict", response_model=list[Detection])
def predict(
    file: UploadFile = File(..., description="JPEG, PNG or WebP image, up to 10 MiB"),
    conf: float = Query(default=0.35, ge=0.05, le=0.95),
):
    contents = file.file.read(MAX_BYTES + 1)
    if len(contents) > MAX_BYTES:
        raise HTTPException(413, "ไฟล์ภาพต้องมีขนาดไม่เกิน 10 MB")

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

    with app.state.predict_lock:
        result = app.state.model.predict(image, imgsz=224, conf=conf, device="cpu", verbose=False)[0]

    boxes = result.boxes
    return [
        Detection(box=tuple(box), class_name=result.names[int(label)], confidence=score)
        for box, label, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
    ]
