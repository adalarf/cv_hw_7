import json
import os
import uvicorn
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError


BASE = os.getenv("TRITON_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = "/v2/models/filament"
CONF, IOU, LIMIT = 0.25, 0.70, 600


def get(path):
    with urlopen(BASE + path, timeout=15) as response:
        print("GET", path, response.status)
        return response.read()


def prepare(image, height, width):
    w, h = image.size
    ratio = min(width / w, height / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (width - nw) // 2, (height - nh) // 2
    canvas = Image.new("RGB", (width, height), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    array = np.asarray(canvas, dtype="<f4") / np.float32(255)
    tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None])
    return tensor, (left, top, nw / w, nh / h)


def infer(tensor, input_name, output_name):
    header = {"inputs": [{"name": input_name, "datatype": "FP32",
                          "shape": list(tensor.shape),
                          "parameters": {"binary_data_size": tensor.nbytes}}],
              "outputs": [{"name": output_name, "parameters": {"binary_data": True}}]}
    prefix = json.dumps(header).encode()
    req = Request(BASE + MODEL + "/infer", data=prefix + tensor.tobytes(),
                  headers={"Content-Type": "application/octet-stream",
                           "Inference-Header-Content-Length": str(len(prefix))})
    with urlopen(req, timeout=180) as response:
        size = int(response.headers["Inference-Header-Content-Length"])
        data = response.read()
        print("POST", MODEL + "/infer", response.status)
    meta = json.loads(data[:size])
    out = meta["outputs"][0]
    if out["datatype"] != "FP32" or out["name"] != output_name:
        raise ValueError(f"Неожиданный выход {out}")
    raw = np.frombuffer(data[size:], dtype="<f4").reshape(out["shape"])
    if not np.isfinite(raw).all():
        raise ValueError("В ответе есть NaN или Inf")
    print("Тензор ответа", raw.shape)
    return raw, meta.get("model_version")


def decode(raw, transform, size):
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 5:
        raise ValueError(f"Ожидался [1,5,N], получен {raw.shape}. Проверьте раздел 7 блокнота.")
    rows = raw[0].T
    rows = rows[(rows[:, 4] >= CONF) & (rows[:, 2] > 0) & (rows[:, 3] > 0)]
    boxes = np.column_stack((rows[:, :2] - rows[:, 2:4] / 2,
                             rows[:, :2] + rows[:, 2:4] / 2))
    order = np.argsort(-rows[:, 4], kind="stable")
    area = rows[:, 2] * rows[:, 3]
    left, top, sx, sy = transform
    detections = []
    while len(order) and len(detections) < LIMIT:
        i, rest = order[0], order[1:]
        coords = (boxes[i] - [left, top, left, top]) / [sx, sy, sx, sy]
        coords = np.clip(coords, 0, [size[0], size[1]] * 2)
        if (coords[2:] > coords[:2]).all():
            detections.append({"class": "filament", "confidence": float(rows[i, 4]),
                               "xyxy": coords.round(3).tolist()})
        wh = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
        inter = np.maximum(wh, 0).prod(axis=1)
        overlap = inter / np.maximum(area[i] + area[rest] - inter, 1e-10)
        order = rest[overlap <= IOU]
    return detections


def check_ready():
    get("/v2/health/ready")
    get(MODEL + "/ready")


def detect(image, filename):
    meta = json.loads(get(MODEL))
    inp, = meta["inputs"]
    out, = meta["outputs"]
    if inp["datatype"] != "FP32" or inp["shape"] != [1, 3, 768, 768]:
        raise ValueError("В этом примере ожидается статический вход FP32 [1,3,768,768].")
    tensor, transform = prepare(image, *inp["shape"][2:])
    raw, version = infer(tensor, inp["name"], out["name"])
    boxes = decode(raw, transform, image.size)
    draw = ImageDraw.Draw(image)
    for det in boxes:
        draw.rectangle(det["xyxy"], outline="lime", width=1)
    return {"image": filename, "model": meta["name"], "version": version,
              "input": inp, "output_shape": list(raw.shape),
              "confidence_threshold": CONF, "nms_iou": IOU, "max_det": LIMIT,
              "count": len(boxes), "detections": boxes}


def save_result(directory, image, report):
    directory.mkdir(parents=True, exist_ok=True)
    image.save(directory / "result.png")
    (directory / "detections.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


app = FastAPI(title="Детекция филаментов", version="1.0")
results = Path("results")
max_bytes = 10 * 1024**2
max_pixels = 16000000


def triton_call(function, *args):
    try:
        return function(*args)
    except HTTPError as exc:
        code = 503 if exc.code in (404, 503) else 502
        raise HTTPException(code, f"Triton вернул {exc.code}") from exc
    except TimeoutError as exc:
        raise HTTPException(504, "Triton не ответил вовремя") from exc
    except URLError as exc:
        code = 504 if isinstance(exc.reason, TimeoutError) else 503
        raise HTTPException(code, "Не удалось подключиться к Triton") from exc
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise HTTPException(502, "Проверьте входы и выходы ONNX-модели в Triton") from exc


@app.get("/health")
def health():
    triton_call(check_ready)
    return {"status": "ready", "model": "filament"}


@app.post("/detect")
def detect_file(file: UploadFile):
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(413, "Файл слишком большой")
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, "Файл слишком большой")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as original:
            if original.width * original.height > max_pixels:
                raise HTTPException(413, "Изображение больше 16 мегапикселей")
            image = ImageOps.exif_transpose(original).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Слишком большое изображение") from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(415, "Ожидается изображение PNG или JPEG") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Не удалось прочитать изображение") from exc

    filename = Path((file.filename or "image").replace("\\", "/")).name
    report = triton_call(detect, image, filename)
    request_id = str(uuid4())
    report.update(id=request_id, image_url=f"/results/{request_id}/image")
    save_result(results / request_id, image, report)

    return report


@app.get("/results/{request_id}/image",
         response_class=FileResponse, 
         responses={200: {"content": {"image/png": {}}}})
def result_image(request_id: UUID):
    path = results / str(request_id) / "result.png"
    if not path.is_file():
        raise HTTPException(404, "Результат не найден")
    return FileResponse(path, media_type="image/png")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
