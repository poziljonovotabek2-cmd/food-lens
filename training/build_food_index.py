"""Build usda_foods.json.gz, the local nutrition index used by food_search.py.

Download the JSON zips for "FNDDS" (survey foods) and "SR Legacy" from
https://fdc.nal.usda.gov/download-datasets and pass them as arguments:

    python training/build_food_index.py survey.zip sr_legacy.zip

USDA FoodData Central data is public domain (CC0).
"""

import gzip
import json
import sys
import zipfile
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "usda_foods.json.gz"
LABELS = {"SurveyFoods": "Survey (FNDDS)", "SRLegacyFoods": "SR Legacy"}
MACROS = (1003, 1005, 1004)  # protein, carbohydrates, fat
ENERGY = (1008, 2048, 2047)  # kcal, in order of preference


def rows(path: str) -> list[list]:
    with zipfile.ZipFile(path) as archive:
        with archive.open(archive.namelist()[0]) as source:
            data = json.load(source)
    result = []
    for key, label in LABELS.items():
        for food in data.get(key, []):
            amounts = {
                item["nutrient"]["id"]: item["amount"]
                for item in food.get("foodNutrients", [])
                if item.get("amount") is not None and "nutrient" in item
            }
            energy = next((amounts[i] for i in ENERGY if i in amounts), None)
            values = [energy, *(amounts.get(i) for i in MACROS)]
            if any(value is None for value in values):
                continue
            result.append([food["fdcId"], food["description"].strip(), label,
                           *(round(float(value), 2) for value in values)])
    return result


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    foods = sorted(row for path in sys.argv[1:] for row in rows(path))
    payload = json.dumps(foods, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    OUTPUT.write_bytes(gzip.compress(payload, 9, mtime=0))
    print(f"{len(foods)} foods, {OUTPUT.stat().st_size / 1024:.0f} KiB -> {OUTPUT.name}")


if __name__ == "__main__":
    main()
