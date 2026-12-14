FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8

WORKDIR /app

# 依赖版本锁定为盒子实测可用的组合（2026-12-13）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 自定义的 ddddocr-slide 识别服务
COPY app.py /app/app.py

EXPOSE 7778

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7778/', timeout=3)" || exit 1

CMD ["python", "/app/app.py"]
