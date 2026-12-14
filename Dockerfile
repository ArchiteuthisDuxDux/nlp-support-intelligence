FROM python:3.12-slim AS foundation
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-service.lock.txt ./
RUN python -m pip install -r requirements-service.lock.txt && useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2)"]
CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM foundation AS bootstrap
COPY service ./service

FROM foundation AS classifier
USER root
COPY requirements-inference.txt ./
RUN python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install -r requirements-inference.txt
COPY src ./src
COPY run_config.json ./
COPY service ./service
USER appuser
