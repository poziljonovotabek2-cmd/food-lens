"""Export reviewed Food Lens corrections from Supabase for offline training.

Only approved rows are exported by default. Pending rows can be exported to a
separate review folder with --status pending, but are never training data.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
from pathlib import Path

import psycopg


BASE_DIR = Path(__file__).resolve().parents[1]
CLASSES_PATH = BASE_DIR / "food101_classes.json"


def class_slug(name: str) -> str:
    """Normalize a display label to a Food-101 class folder name."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def export_feedback(status: str, output: Path) -> tuple[int, int]:
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise SystemExit("Set DATABASE_URL in the environment; do not put it in this script.")

    with CLASSES_PATH.open("r", encoding="utf-8") as source:
        classes = json.load(source)
    known_classes = set(classes)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    exported = skipped = 0
    review_cards: list[str] = []

    with psycopg.connect(database_url, connect_timeout=10) as connection:
        rows = connection.execute(
            """SELECT id, created_at, predicted_food, corrected_food, image_jpeg
               FROM food_feedback
               WHERE review_status = %s
               ORDER BY created_at, id""",
            (status,),
        )
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=["id", "created_at", "predicted_food", "corrected_food", "class", "image"],
            )
            writer.writeheader()
            for feedback_id, created_at, predicted, corrected, image_bytes in rows:
                label = class_slug(corrected)
                if status == "approved" and label not in known_classes:
                    skipped += 1
                    continue
                relative_path = Path(label) / f"{feedback_id}.jpg"
                image_path = output / relative_path
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(image_bytes)
                writer.writerow({
                    "id": str(feedback_id),
                    "created_at": created_at.isoformat(),
                    "predicted_food": predicted,
                    "corrected_food": corrected,
                    "class": label,
                    "image": relative_path.as_posix(),
                })
                if status == "pending":
                    review_cards.append(
                        "<article><img loading='lazy' src='{}' alt='Correction photo'>"
                        "<p><b>Suggested:</b> {}<br><b>Predicted:</b> {}<br>"
                        "<code>{}</code></p></article>".format(
                            html.escape(relative_path.as_posix(), quote=True),
                            html.escape(corrected), html.escape(predicted), html.escape(str(feedback_id)),
                        )
                    )
                exported += 1

    if status == "pending":
        review_html = """<!doctype html><meta charset="utf-8"><title>Review Food Lens corrections</title>
<style>body{font:16px system-ui;margin:24px;background:#f5f4ef;color:#20231e}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px}article{background:white;border:1px solid #ddd;border-radius:12px;padding:12px}img{width:100%;height:180px;object-fit:contain;background:#eee}code{overflow-wrap:anywhere}</style>
<h1>Pending corrections</h1><p>Check that each photo matches its suggested food. Approve only labels you have verified.</p><main>
""" + "\n".join(review_cards) + "\n</main>\n"
        (output / "review.html").write_text(review_html, encoding="utf-8")

    (output / "export_metadata.json").write_text(
        json.dumps({"review_status": status, "exported": exported, "skipped": skipped}, indent=2),
        encoding="utf-8",
    )

    return exported, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status",
        choices=("pending", "approved"),
        default="approved",
        help="pending exports are for human review only; approved exports are for training",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training_data/feedback-approved"),
        help="local output folder (ignored by Git)",
    )
    args = parser.parse_args()
    exported, skipped = export_feedback(args.status, args.output)
    print(f"Exported {exported} {args.status} examples; skipped {skipped} labels outside Food-101.")
    if args.status == "pending":
        print("Review these images and approve only correct labels in Supabase before exporting for training.")


if __name__ == "__main__":
    main()
