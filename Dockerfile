FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface

WORKDIR /app

RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu \
       torch==2.15.0 torchvision==0.29.2

COPY requirements-web.txt /tmp/requirements-web.txt
RUN python -m pip install -r /tmp/requirements-web.txt

COPY main.py food_search.py food101_classes.json usda_foods.json.gz ./
COPY static ./static

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /tmp/huggingface \
    && chown -R appuser:appuser /app /tmp/huggingface

USER appuser
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
