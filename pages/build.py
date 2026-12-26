"""Build the static browser version of Food Lens for GitHub Pages.

    npm pack onnxruntime-web@1.31.1 && tar xzf onnxruntime-web-1.31.1.tgz
    python pages/build.py food101.onnx package/dist site

See the "Free online version" section in README.md.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

PAGES = Path(__file__).resolve().parent
ROOT = PAGES.parent
sys.path.insert(0, str(ROOT))
import food_search  # noqa: E402

REPOSITORY = "https://github.com/poziljonovotabek2-cmd/food-lens"
ORT_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


def search_data() -> dict:
    index = food_search.food_index()
    return {
        "classes": json.loads((ROOT / "food101_classes.json").read_text(encoding="utf-8")),
        "foods": [[*row, base] for row, base in zip(index.rows, index.base)],
        "stop": sorted(food_search.STOP), "plain": sorted(food_search.PLAIN),
        "unusual": sorted(food_search.UNUSUAL), "aliases": food_search.ALIASES,
        "similarOnly": sorted(food_search.SIMILAR_ONLY), "russian": food_search.RUSSIAN,
        "russianModifiers": food_search.RUSSIAN_MODIFIERS, "russianStop": sorted(food_search.RUSSIAN_STOP),
        "russianEnding": food_search.RUSSIAN_ENDING.pattern,
    }


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"Expected exactly one {old!r} in static/index.html")
    return text.replace(old, new)


def digest(paths: list[Path]) -> str:
    total = hashlib.sha256()
    for path in paths:
        total.update(path.read_bytes())
    return total.hexdigest()[:12]


def build(model: Path, ort: Path, site: Path) -> None:
    if site.exists():
        raise SystemExit(f"{site} already exists; choose a new folder")
    static = site / "static"
    (static / "ort").mkdir(parents=True)

    html = (ROOT / "static/index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="static/')
    html = replace_once(html, 'href="/docs"', f'href="{REPOSITORY}"')
    html = replace_once(html, "register('/service-worker.js')", "register('service-worker.js')")
    html = replace_once(html, "  <script>\n", '  <script src="static/food_search.js"></script>\n'
                        '  <script src="static/browser_api.js"></script>\n  <script>\n')
    (site / "index.html").write_text(html, encoding="utf-8")

    manifest = json.loads((ROOT / "static/manifest.webmanifest").read_text(encoding="utf-8"))
    manifest.update(start_url="../", scope="../")
    manifest.pop("id", None)
    for icon in manifest["icons"]:
        icon["src"] = icon["src"].removeprefix("/static/")
        shutil.copy(ROOT / "static" / icon["src"], static)
    (static / "manifest.webmanifest").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in ("icon-180.png", "phone-photo-test-log.csv"):
        shutil.copy(ROOT / "static" / name, static)
    for name in ("food_search.js", "browser_api.js"):
        shutil.copy(PAGES / name, static)
    (static / "search_data.json").write_text(
        json.dumps(search_data(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    shell = [site / "index.html", *sorted(path for path in static.iterdir() if path.is_file())]
    shutil.copy(model, static / "food101.onnx")
    for name in ORT_FILES:
        shutil.copy(ort / name, static / "ort")
    large = [static / "food101.onnx", *(static / "ort" / name for name in ORT_FILES)]

    worker = (PAGES / "service-worker.js").read_text(encoding="utf-8")
    files = ["./", *(path.relative_to(site).as_posix() for path in shell[1:])]
    worker = (worker.replace("__SHELL_VERSION__", digest([*shell, PAGES / "service-worker.js"]))
              .replace("__MODEL_VERSION__", digest(large)).replace("__SHELL_FILES__", json.dumps(files)))
    (site / "service-worker.js").write_text(worker, encoding="utf-8")
    (site / ".nojekyll").touch()
    print(f"Built {site}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    build(*(Path(argument) for argument in sys.argv[1:]))
