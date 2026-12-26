"""Backend tests. Run from the project root: python -m unittest tests.test_main"""

import asyncio
import io
import json
import struct
import tempfile
import unittest
import urllib.error
import zlib
from pathlib import Path
from unittest import mock

from fastapi import HTTPException, UploadFile
from PIL import Image

import main


def jpeg(image: Image.Image, orientation: int | None = None) -> bytes:
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95, exif=exif)
    return buffer.getvalue()


def huge_png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 30000, 30000, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"0")) + chunk(b"IEND", b""))


class DecodeTests(unittest.TestCase):
    def test_applies_exif_rotation(self):
        upright = Image.new("RGB", (80, 40), "blue")
        upright.paste("red", (0, 0, 40, 40))
        decoded = main._decode_image(jpeg(upright.rotate(90, expand=True), 6))
        self.assertEqual(decoded.size, (80, 40))
        self.assertGreater(decoded.getpixel((10, 20))[0], 200)
        self.assertGreater(decoded.getpixel((70, 20))[2], 200)

    def test_rejects_bad_images(self):
        truncated = jpeg(Image.new("RGB", (200, 200)))[:-200]
        for content, status in ((b"hello", 400), (b"", 400), (truncated, 400), (huge_png(), 413)):
            with self.subTest(status=status, size=len(content)):
                with self.assertRaises(HTTPException) as caught:
                    main._decode_image(content)
                self.assertEqual(caught.exception.status_code, status)


class NutritionTests(unittest.TestCase):
    def setUp(self):
        main.nutrition_cache.clear()

    def test_caches_results_but_not_misses(self):
        with mock.patch.object(main, "_usda_search", return_value=[{"fdc_id": 1}]) as search:
            main._cached_usda_search("Apple pie")
            main._cached_usda_search("  apple  PIE ")
            self.assertEqual(search.call_count, 1)
        with mock.patch.object(main, "_usda_search", return_value=[]) as search:
            main._cached_usda_search("nothing")
            main._cached_usda_search("nothing")
            self.assertEqual(search.call_count, 2)

    def test_search_uses_live_api_only_as_fallback(self):
        with mock.patch.object(main, "_usda_search", return_value=[{"fdc_id": 1}]) as live:
            self.assertTrue(asyncio.run(main.nutrition_search("rice"))["foods"])
            self.assertEqual(asyncio.run(main.nutrition_search("хачапури"))["foods"], [])
            live.assert_not_called()
            self.assertEqual(asyncio.run(main.nutrition_search("asdfgh"))["foods"], [{"fdc_id": 1}])
            live.assert_called_once_with("asdfgh")

    def test_cache_is_bounded(self):
        with mock.patch.object(main, "NUTRITION_CACHE_SIZE", 3), \
                mock.patch.object(main, "_usda_search", return_value=[{"fdc_id": 1}]):
            for number in range(10):
                main._cached_usda_search(f"food {number}")
        self.assertEqual(len(main.nutrition_cache), 3)

    def test_barcode_errors(self):
        def status(barcode, code=None):
            error = urllib.error.HTTPError("", code, "", {}, None) if code else None
            with mock.patch.object(main, "_open_food_facts_product", side_effect=error):
                with self.assertRaises(HTTPException) as caught:
                    asyncio.run(main.nutrition_by_barcode(barcode))
            return caught.exception.status_code

        self.assertEqual(status("12345678", 404), 404)
        self.assertEqual(status("12345678", 500), 502)
        self.assertEqual(status("²²²²²²²²"), 422)


class FeedbackTests(unittest.TestCase):
    def test_saves_label_and_photo(self):
        upload = UploadFile(io.BytesIO(jpeg(Image.new("RGB", (30, 20)))))
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(main, "BASE_DIR", Path(folder)), \
                mock.patch.object(main, "DATABASE_URL", ""):
            result = asyncio.run(main.save_correction(upload, "churros", "pancakes"))
            record = json.loads((Path(folder) / "feedback/labels.jsonl").read_text())
            self.assertEqual(record["id"], result["id"])
            self.assertEqual(record["corrected_food"], "pancakes")
            self.assertTrue((Path(folder) / "feedback" / record["image"]).is_file())


@unittest.skipUnless(main.MODEL_PATH.is_file(), "model checkpoint not available")
class PredictTests(unittest.TestCase):
    def test_returns_ranked_predictions(self):
        with mock.patch.object(main, "DATABASE_URL", ""):
            main.load_model()
        upload = UploadFile(io.BytesIO(jpeg(Image.new("RGB", (300, 300), "orange"))))
        predictions = asyncio.run(main.predict(upload, 3))["predictions"]
        scores = [item["confidence"] for item in predictions]
        self.assertEqual(len(predictions), 3)
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
