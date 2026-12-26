# Food-101 FastAPI

This app serves the EfficientNet-B0 Food-101 model trained in Colab. It returns the top food guesses for an uploaded image and can estimate calories and macros using a USDA FoodData Central record and a serving weight entered by the user.

## 1. Put the model files here

Copy these two files from Google Drive into this project folder:

- `Food101_model.pt`
- `food101_classes.json`

In the Colab notebook, after the cell that defines `classes`, run this once to create the class list in Drive:

```python
import json
from google.colab import drive

drive.mount("/content/drive")
with open("/content/drive/MyDrive/food101_classes.json", "w") as f:
    json.dump(classes, f)
```

Then download both files from Drive and place them beside `main.py`. The labels must be in the same order as the model's 101 output classes.

## 2. Install the environment on the SSD

```bash
python3 -m venv --copies /mnt/ssd/food101-api-venv
source /mnt/ssd/food101-api-venv/bin/activate
export PIP_CACHE_DIR=/mnt/ssd/pip-cache
export TMPDIR=/mnt/ssd/tmp
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The environment and packages are already installed at `/mnt/ssd/food101-api-venv` on this laptop. To select it in VS Code, open the Command Palette (`Ctrl+Shift+P`), choose **Python: Select Interpreter**, then choose **Enter interpreter path** and enter:

```text
/mnt/ssd/food101-api-venv/bin/python
```

## 3. Run the app and API

In the VS Code terminal, from this project folder, activate the SSD environment and start the server:

```bash
source /mnt/ssd/food101-api-venv/bin/activate
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> for the food photo app. Choose or take a photo; the app shows the top three model guesses. Tap a guess to use it, then choose the closest USDA nutrition match and confirm it before saving. A low-confidence result (below 20%) says “Not sure” and still lets the user select one of the top three guesses or search manually. The classifier can still confidently mislabel non-food images because it only knows the 101 Food-101 categories. Camera access is available on localhost when the browser grants permission. The app supports English and Russian. Open <http://127.0.0.1:8000/docs> to use the API directly. Keep the `.pt` checkpoint local; it is excluded from Git by `.gitignore`.

Meal history, favorites, and the correction-list summary use this browser's local storage and do not sync between browsers or devices. Serving presets are rough portion guides; the estimate still depends on the actual weight, food match, and recipe. A correction submission is stored by the API as pending human review and does not train the model automatically.

History is grouped by date and includes a seven-day calorie chart. Use **Log again** on a recent meal or **Use** on a favorite to add it again without a photo. To log a meal with several foods, look up each food manually, confirm its USDA match, and choose **Add item to this meal**. After staging all its foods, save them together as one meal. You can optionally enter a daily calorie goal; progress is stored only in this browser. Use **Download JSON backup** to export meals, favorites, corrections, and the goal, or **Download meals CSV** for spreadsheet use. Import a JSON backup to merge its entries into this browser. Clearing browser site data removes local history and settings, so keep the JSON backup somewhere safe.

## Free online version

<https://poziljonovotabek2-cmd.github.io/food-lens/> runs on GitHub Pages without a server. The model, food search, and page all run in the visitor's browser, and photos are never uploaded. Corrections stay in that browser and are not collected for training. The model file is public there, because the browser has to download it.

The page itself is the same `static/index.html`; `pages/` holds the code that replaces the server. To publish a new version, build into a new folder and push its contents to the `gh-pages` branch:

```bash
pip install onnx onnxscript
python pages/export_model.py food101.onnx
npm pack onnxruntime-web@1.31.1 && tar xzf onnxruntime-web-1.31.1.tgz
python pages/build.py food101.onnx package/dist site
```

Pushing to `main` alone does not update the online version.

## Food search

`food_search.py` searches `usda_foods.json.gz`, a bundled copy of about 13,000 USDA foods (FNDDS and SR Legacy, public domain). It ranks everyday forms first, tolerates typos, and translates common Russian food names. The live USDA API is used only when the bundled data has no match. When USDA has no entry for a dish, the app says it is showing similar foods.

To add a Russian word or another name for a food, edit `RUSSIAN` or `ALIASES` in `food_search.py`. To refresh the data, see `training/build_food_index.py`.

## Run the tests

```bash
source /mnt/ssd/food101-api-venv/bin/activate
python -m unittest tests.test_main tests.test_food_search tests.test_browser_search
```

The tests do not need a database or internet access. The prediction test is skipped when the model checkpoint is missing.

## Install Food Lens on a phone

The app is a Progressive Web App. Serve it from HTTPS (or localhost during development), open it in a supported browser, and choose **Install app** or **Add to Home Screen**. The service worker keeps the app shell available offline; saved meals remain in that browser's local storage and can be viewed without a connection. Food recognition and USDA nutrition search still need internet access. iPhone/iPad users can use Safari's Share menu and choose **Add to Home Screen**.

## Check predictions with phone photos

Download [`static/phone-photo-test-log.csv`](static/phone-photo-test-log.csv) and fill one row per photo for 50–100 real examples. Include local dishes and difficult lighting/backgrounds; record the actual food, top prediction and confidence, whether the correct class appeared in the top three, and any useful USDA match. This helps identify practical failure patterns; the CSV is an evaluation worksheet, not an automatic training feed.

For nutrition estimates, choose the closest USDA match shown under the food result, press **Confirm this food match**, enter the food's weight in grams, then press **Save this meal**. Manual food entry uses the same USDA search for foods the image classifier does not recognize. The app scales USDA values per 100 g to that portion. It cannot determine portion weight from the photo, and recipes can differ substantially. FoodData Central is the nutrient-data source; the published data are public domain under CC0. The app uses USDA's `DEMO_KEY` by default for initial exploration, with low rate limits. For regular use, request a free data.gov key from the [USDA API guide](https://fdc.nal.usda.gov/api-guide/) and set it before starting Uvicorn:

```bash
export FDC_API_KEY="your-data-gov-key"
```

The key stays on the server and is not sent to the browser. The Food-101 model itself remains a food classifier; nutrition is looked up rather than predicted from the image. The user can submit a corrected label; the photo and correction are stored as pending review in Supabase (or under `feedback/` locally). Corrections do **not** update model weights automatically. See [`training/README.md`](training/README.md) for review, approved export, and Colab batch fine-tuning with validation and a candidate checkpoint.

To store either file elsewhere, set `FOOD101_MODEL_PATH` or `FOOD101_CLASSES_PATH` before starting Uvicorn.

## Deploy on AWS with Supabase

The `Dockerfile` and `compose.yaml` run the app and Caddy on a Linux server. Supabase hosts PostgreSQL. The app connects to it with `DATABASE_URL`; it stores correction labels, timestamps, and JPEGs in the `food_feedback` table. The connection string belongs only in the server's private `.env` file, which Git ignores. This setup serves plain HTTP on port 80 for a temporary IP-based URL; use a domain and HTTPS before relying on camera access or sending sensitive information.

1. Create a Supabase project near the AWS region you plan to use. In **Connect**, copy the Session Pooler URI and make sure it uses TLS (`sslmode=require`). Put that URI in `.env` as `DATABASE_URL`; substitute the actual project reference and database password. Never put the URI in browser JavaScript or commit it.
2. Create a Linux AWS server with enough RAM for CPU inference. Install Docker Engine and its Compose plugin.
3. For the temporary IP URL, allow inbound TCP port 80 in the AWS firewall. Plain HTTP does not encrypt traffic; use a domain and HTTPS before enabling the camera or inviting people to send private images.
4. Copy this project to the server. Create `.env` from `.env.example`, set `DATABASE_URL`, and keep `.env` private.
5. Create `models/` and copy `Food101_model.pt` into it. The model file is deliberately excluded from Git and the Docker image.
6. Start the app with `docker compose up -d --build`. Open `http://server-ip` after the containers start. To use HTTPS later, point a domain to the server and configure Caddy with that domain.

On first startup, the API creates the `food_feedback` table in Supabase Postgres. A database connection failure prevents startup, so confirm the URI and database network access if the app container exits. The photos are stored as Postgres `BYTEA` values in this first version; monitor Supabase database usage as users send corrections. `FDC_API_KEY` may be set in `.env`; otherwise, the low-limit USDA `DEMO_KEY` is used. See the official [Caddy HTTPS requirements](https://caddyserver.com/docs/automatic-https) for DNS and firewall details.
