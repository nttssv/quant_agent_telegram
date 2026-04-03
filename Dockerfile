# QuantAgent Telegram bot — Python 3.11, TA-Lib from official .deb
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends wget ca-certificates \
    && ARCH=$(dpkg --print-architecture) \
    && case "$ARCH" in \
         amd64) DEB_ARCH=amd64 ;; \
         arm64) DEB_ARCH=arm64 ;; \
         *) echo "Unsupported dpkg architecture: $ARCH (need amd64 or arm64)" && exit 1 ;; \
       esac \
    && wget -q "https://github.com/TA-Lib/ta-lib/releases/download/v0.6.4/ta-lib_0.6.4_${DEB_ARCH}.deb" \
    && dpkg -i "ta-lib_0.6.4_${DEB_ARCH}.deb" \
    && rm "ta-lib_0.6.4_${DEB_ARCH}.deb" \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y build-essential wget \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

COPY . .

CMD ["python", "telegram_bot.py"]
