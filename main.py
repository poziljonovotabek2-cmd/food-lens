"""FastAPI service for the Food-101 EfficientNet-B0 checkpoint."""

import io
import json
import os
import asyncio
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

from food_search import food_index, translate


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("FOOD101_MODEL_PATH",
                  BASE_DIR / "Food101_model.pt"))
CLASSES_PATH = Path(os.getenv("FOOD101_CLASSES_PATH",
                    BASE_DIR / "food101_classes.json"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 64_000_000
NUTRITION_CACHE_SECONDS = 24 * 60 * 60
NUTRITION_CACHE_SIZE = 512
FDC_API_KEY = os.getenv("FDC_API_KEY", "DEMO_KEY")
FDC_BASE_URL = "https://api.nal.usda.gov/fdc/v1"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
HF_MODEL_REPO_ID = os.getenv("HF_MODEL_REPO_ID", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await asyncio.to_thread(load_model)
    await asyncio.to_thread(food_index)
    yield


app = FastAPI(title="Food-101 Classifier API", version="1.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
model: torch.nn.Module | None = None
classes: list[str] = []
inference_lock = threading.Lock()
feedback_file_lock = threading.Lock()
nutrition_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
nutrition_cache_lock = threading.Lock()

preprocess = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_model() -> None:
    global model, classes
    model_path = MODEL_PATH
    if not model_path.is_file() and HF_MODEL_REPO_ID:
        from huggingface_hub import hf_hub_download

        model_path = Path(hf_hub_download(
            repo_id=HF_MODEL_REPO_ID,
            filename=MODEL_PATH.name,
            token=HF_TOKEN,
        ))
    if not model_path.is_file():
        raise RuntimeError(
            f"Model checkpoint not found: {MODEL_PATH}. Copy Food101_model.pt here, "
            "set FOOD101_MODEL_PATH, or configure HF_MODEL_REPO_ID."
        )
    if not CLASSES_PATH.is_file():
        raise RuntimeError(
            f"Class list not found: {CLASSES_PATH}. Export food101_classes.json "
            "from your Colab notebook and copy it here."
        )

    with CLASSES_PATH.open("r", encoding="utf-8") as file:
        classes = json.load(file)
    if not isinstance(classes, list) or len(classes) != 101 or not all(
        isinstance(name, str) for name in classes
    ):
        raise RuntimeError(
            "food101_classes.json must be a JSON list of 101 class names.")

    classifier = models.efficientnet_b0(weights=None)
    classifier.classifier[1] = torch.nn.Linear(
        classifier.classifier[1].in_features, len(classes)
    )
    try:
        state_dict: Any = torch.load(
            model_path, map_location=DEVICE, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        state_dict = torch.load(model_path, map_location=DEVICE)
    classifier.load_state_dict(state_dict)
    classifier.to(DEVICE).eval()
    model = classifier

    if DATABASE_URL:
        import psycopg

        with psycopg.connect(DATABASE_URL, connect_timeout=8) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS food_feedback (
                    id UUID PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL,
                    predicted_food TEXT NOT NULL,
                    corrected_food TEXT NOT NULL,
                    image_jpeg BYTEA NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending'
                )
            """)
            # Migrate existing installations without changing old labels into
            # trusted training examples. Every existing row starts pending.
            connection.execute("""
                ALTER TABLE food_feedback
                ADD COLUMN IF NOT EXISTS review_status TEXT NOT NULL DEFAULT 'pending'
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS food_feedback_review_status_idx
                ON food_feedback (review_status, created_at)
            """)


@app.get("/", include_in_schema=False)
def app_home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/service-worker.js", include_in_schema=False)
def service_worker() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "sw.js", media_type="application/javascript")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok" if model is not None else "model_not_loaded", "device": str(DEVICE)}


@app.get("/classes")
def get_classes() -> dict[str, Any]:
    if not classes:
        raise HTTPException(status_code=503, detail="Class list is not loaded")
    return {"count": len(classes), "classes": classes}


def _decode_image(content: bytes) -> Image.Image:
    """Decode an upload as upright RGB, rejecting unreadable or huge images."""
    try:
        image = Image.open(io.BytesIO(content))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError
        # Phones often store sideways pixels plus an EXIF rotation tag.
        return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413, detail="Image dimensions are too large") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise HTTPException(
            status_code=400, detail="Could not read this image file") from None


def _nutrient_values(food: dict[str, Any]) -> dict[str, float | None]:
    """Read USDA nutrient amounts, normally reported per 100 g of food."""
    values: dict[int, tuple[float, str]] = {}
    for nutrient in food.get("foodNutrients", []):
        nutrient_id = nutrient.get("nutrientId")
        amount = nutrient.get("value", nutrient.get("amount"))
        unit = str(nutrient.get("unitName", "")).upper()
        if nutrient_id is None or amount is None:
            continue
        try:
            values[int(nutrient_id)] = (float(amount), unit)
        except (TypeError, ValueError):
            continue

    energy = values.get(1008) or values.get(2048) or values.get(2047)
    kcal = None
    if energy:
        kcal = energy[0] / 4.184 if energy[1] in {"KJ", "KILOJOULE"} else energy[0]

    protein = values.get(1003)
    carbs = values.get(1005)
    fat = values.get(1004)
    return {
        "calories_kcal": round(kcal, 2) if kcal is not None else None,
        "protein_g": round(protein[0], 2) if protein else None,
        "carbohydrates_g": round(carbs[0], 2) if carbs else None,
        "fat_g": round(fat[0], 2) if fat else None,
    }


def _usda_search(query: str) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"api_key": FDC_API_KEY})
    url = f"{FDC_BASE_URL}/foods/search?{params}"
    payload = json.dumps({
        "query": query,
        "dataType": ["Foundation", "SR Legacy", "Survey (FNDDS)"],
        "pageSize": 10,
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "FoodLens/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        data = json.loads(response.read().decode("utf-8"))
    results = []
    for food in data.get("foods", []):
        nutrients = _nutrient_values(food)
        if any(value is None for value in nutrients.values()):
            continue
        results.append({
            "fdc_id": food.get("fdcId"),
            "description": food.get("description", "USDA food"),
            "data_type": food.get("dataType", "USDA"),
            "per_100g": nutrients,
        })
    return results


def _cached_usda_search(query: str) -> list[dict[str, Any]]:
    """Reuse recent results so repeat foods do not spend the USDA rate limit."""
    key = " ".join(query.lower().split())
    now = time.monotonic()
    with nutrition_cache_lock:
        cached = nutrition_cache.get(key)
        if cached and now - cached[0] < NUTRITION_CACHE_SECONDS:
            return cached[1]
    foods = _usda_search(query)
    if foods:
        with nutrition_cache_lock:
            nutrition_cache.pop(key, None)
            while len(nutrition_cache) >= NUTRITION_CACHE_SIZE:
                nutrition_cache.pop(next(iter(nutrition_cache)))
            nutrition_cache[key] = (now, foods)
    return foods


@app.get("/nutrition/search")
async def nutrition_search(query: str) -> dict[str, Any]:
    query = query.strip()
    if not query or len(query) > 80:
        raise HTTPException(status_code=422, detail="Enter a food name up to 80 characters")
    foods, exact = await asyncio.to_thread(food_index().search, query)
    if foods:
        return {"query": query, "source": "USDA FoodData Central", "exact": exact, "foods": foods}
    english = translate(query)
    if not english:  # An unknown Russian word: USDA only has English names.
        return {"query": query, "source": "USDA FoodData Central", "exact": True, "foods": []}
    # Nothing in the bundled data: ask the live USDA service before giving up.
    try:
        foods = await asyncio.to_thread(_cached_usda_search, english)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            raise HTTPException(status_code=503, detail="USDA request limit reached. Try again later.") from None
        raise HTTPException(status_code=502, detail="USDA nutrition service returned an error") from None
    except (urllib.error.URLError, TimeoutError):
        raise HTTPException(status_code=502, detail="Could not reach USDA FoodData Central") from None
    except (json.JSONDecodeError, KeyError, TypeError):
        raise HTTPException(status_code=502, detail="USDA returned an unreadable nutrition response") from None
    return {"query": query, "source": "USDA FoodData Central", "exact": True, "foods": foods}


def _open_food_facts_product(barcode: str) -> dict[str, Any]:
    fields = urllib.parse.urlencode({"fields": "code,product_name,brands,nutriments"})
    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json?{fields}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FoodLens/1.0 (food nutrition lookup)"},
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        data = json.loads(response.read().decode("utf-8"))
    if data.get("status") != 1:
        raise LookupError("Product barcode was not found")
    product = data.get("product") or {}
    nutrients = product.get("nutriments") or {}
    calories = nutrients.get("energy-kcal_100g")
    if calories is None:
        energy_kj = nutrients.get("energy_100g")
        calories = float(energy_kj) / 4.184 if energy_kj is not None else None
    values = {
        "calories_kcal": calories,
        "protein_g": nutrients.get("proteins_100g"),
        "carbohydrates_g": nutrients.get("carbohydrates_100g"),
        "fat_g": nutrients.get("fat_100g"),
    }
    if any(value is None for value in values.values()):
        raise ValueError("Product has incomplete nutrition data")
    try:
        per_100g = {key: round(float(value), 2) for key, value in values.items()}
    except (TypeError, ValueError):
        raise ValueError("Product has invalid nutrition data") from None
    name = str(product.get("product_name") or "Packaged food").strip()
    brand = str(product.get("brands") or "").strip()
    description = f"{brand} {name}".strip()
    return {"description": description, "per_100g": per_100g}


@app.get("/nutrition/barcode/{barcode}")
async def nutrition_by_barcode(barcode: str) -> dict[str, Any]:
    if not (barcode.isascii() and barcode.isdigit()) or not 8 <= len(barcode) <= 14:
        raise HTTPException(status_code=422, detail="Enter a barcode with 8 to 14 digits")
    try:
        food = await asyncio.to_thread(_open_food_facts_product, barcode)
    except LookupError:
        raise HTTPException(status_code=404, detail="Barcode not found. Try searching for the food name instead.") from None
    except ValueError:
        raise HTTPException(status_code=422, detail="This product has incomplete nutrition data. Search for its name instead.") from None
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise HTTPException(status_code=404, detail="Barcode not found. Try searching for the food name instead.") from None
        raise HTTPException(status_code=502, detail="Open Food Facts returned an error") from None
    except (urllib.error.URLError, TimeoutError):
        raise HTTPException(status_code=502, detail="Could not reach Open Food Facts") from None
    except (json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=502, detail="Open Food Facts returned unreadable product data") from None
    return {"barcode": barcode, "source": "Open Food Facts", "food": food}


@app.post("/feedback")
async def save_correction(
    file: UploadFile = File(...),
    predicted_food: str = Form(...),
    corrected_food: str = Form(...),
) -> dict[str, str]:
    """Save a labeled correction example for a future reviewed fine-tune."""
    predicted_food = predicted_food.strip()[:100]
    corrected_food = corrected_food.strip()[:100]
    if not predicted_food or not corrected_food:
        raise HTTPException(status_code=422, detail="Both food names are required")
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller")
    image = await asyncio.to_thread(_decode_image, content)

    feedback_uuid = uuid.uuid4()
    feedback_id = feedback_uuid.hex
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="JPEG", quality=90, optimize=True)
    image_bytes = image_buffer.getvalue()
    record = {
        "id": feedback_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_food": predicted_food,
        "corrected_food": corrected_food,
        "review_status": "pending",
    }
    if DATABASE_URL:
        try:
            await asyncio.to_thread(_store_feedback_in_database,
                                    feedback_uuid, record, image_bytes)
        except Exception:
            raise HTTPException(
                status_code=503,
                detail="Could not save the correction to the feedback database",
            ) from None
    else:
        await asyncio.to_thread(_store_feedback_locally, record, image_bytes)
    return {
        "status": "saved",
        "id": feedback_id,
        "review_status": "pending",
        "message": "Correction saved for human review; it does not train the model automatically",
    }


def _store_feedback_locally(record: dict[str, str], image_bytes: bytes) -> None:
    feedback_dir = BASE_DIR / "feedback"
    image_name = f"images/{record['id']}.jpg"
    (feedback_dir / "images").mkdir(parents=True, exist_ok=True)
    (feedback_dir / image_name).write_bytes(image_bytes)
    line = json.dumps({**record, "image": image_name}, ensure_ascii=False) + "\n"
    with feedback_file_lock:
        with (feedback_dir / "labels.jsonl").open("a", encoding="utf-8") as output:
            output.write(line)


def _store_feedback_in_database(
    feedback_id: uuid.UUID,
    record: dict[str, str],
    image_bytes: bytes,
) -> None:
    import psycopg

    with psycopg.connect(DATABASE_URL, connect_timeout=8) as connection:
        connection.execute(
            """INSERT INTO food_feedback
               (id, created_at, predicted_food, corrected_food, image_jpeg)
               VALUES (%s, %s, %s, %s, %s)""",
            (feedback_id, datetime.fromisoformat(record["timestamp"]), record["predicted_food"],
             record["corrected_food"], image_bytes),
        )


def _classify(content: bytes, top_k: int) -> list[dict[str, Any]]:
    tensor = preprocess(_decode_image(content)).unsqueeze(0).to(DEVICE)
    with inference_lock, torch.inference_mode():
        probabilities = torch.softmax(model(tensor)[0], dim=0)
        scores, indices = probabilities.topk(min(top_k, len(classes)))
    return [
        {"food": classes[index], "confidence": round(float(score), 4)}
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist())
    ]


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    if not 1 <= top_k <= 10:
        raise HTTPException(
            status_code=422, detail="top_k must be between 1 and 10")

    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413, detail="Image must be 10 MB or smaller")
    # Run off the event loop so other requests stay responsive.
    return {"predictions": await asyncio.to_thread(_classify, content, top_k)}
