# Reviewed correction and batch fine-tuning workflow

Food Lens corrections are examples for possible future training. They do not
change the live model. The API stores database corrections with
`review_status='pending'`; a human must inspect and approve a label first.
Existing rows are migrated to `pending` when the updated API starts.

## 1. Review pending photos

Run from the project root in an environment with the project dependencies
installed. Set `DATABASE_URL` privately in the shell. Do not paste it into this
file, a notebook cell, or GitHub.

```bash
export DATABASE_URL='your-private-Supabase-connection-uri'
python training/export_feedback.py --status pending --output training_data/review-pending
```

Open `training_data/review-pending/review.html` and check each photo against
the suggested corrected name. The `manifest.csv` maps each image to its UUID.
Exporting pending examples is only for review; the fine-tuning script refuses
to use this folder unless you explicitly pass it as the approved folder.

For each verified correction, mark its UUID approved in the Supabase SQL
Editor. Reject incorrect or unclear labels instead:

```sql
UPDATE public.food_feedback
SET review_status = 'approved'
WHERE id = 'UUID_FROM_MANIFEST' AND review_status = 'pending';

UPDATE public.food_feedback
SET review_status = 'rejected'
WHERE id = 'UUID_FROM_MANIFEST' AND review_status = 'pending';
```

Only export photos that you have permission to use for training. Keep exported
photos private and delete review/export folders when they are no longer needed.

## 2. Export approved Food-101 examples

Use the same private `DATABASE_URL` setting:

```bash
python training/export_feedback.py --status approved --output training_data/feedback-approved
```

This exports only approved rows whose corrected name maps to one of the
existing 101 classes. Other names are skipped and counted; adding new food
classes is a separate dataset and model-head change.

## 3. Fine-tune in Colab

Use a GPU runtime with enough disk space. Place these items in the Colab
runtime or mount a private Google Drive folder containing them:

- The official Food-101 directory with `images/`, `meta/train.txt`, and
  `meta/test.txt`.
- `Food101_model.pt` and `food101_classes.json` from your private backup.
- The approved export folder from the previous step.
- This repository's `training/fine_tune.py`.

The script makes a deterministic stratified validation split from the official
training split, mixes approved feedback into training only, and logs validation
metrics each epoch. It does not select a checkpoint using validation or test
scores: it saves the final requested epoch, then reports the original and
candidate model once on Food-101's official test split and writes per-class
metrics. Treat the test comparison as one final check; changing settings based
on the test score and rerunning turns it into training feedback. It removes
obvious perceptual-hash matches between approved photos and test images before
training. This is not a full duplicate-detection system, so review likely
duplicates too.

Example Colab command (adjust the paths):

```bash
python training/fine_tune.py \
  --food101-root /content/food-101 \
  --checkpoint /content/drive/MyDrive/Food101_model.pt \
  --classes /content/drive/MyDrive/food101_classes.json \
  --feedback /content/training_data/feedback-approved \
  --output /content/candidate/Food101_model_candidate.pt
```

The candidate is never deployed automatically. Read the generated
`Food101_model_candidate.metrics.json`, compare top-1, macro, and per-class
accuracy, and keep the old checkpoint unless the candidate improves the
held-out results without unacceptable class regressions. Do not treat the
official test score as independent if that split was used in any earlier
training or model selection.

The official Food-101 training images include some noisy labels, so approved
feedback supplements rather than replaces the source training data. The
dataset authors describe this label noise on the [Food-101 page](https://data.vision.ee.ethz.ch/cvl/vision2/datasets_extra/food-101/).
