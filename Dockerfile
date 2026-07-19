FROM python:3.10-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["python", "-m", "neuromorphic_event_backend.cli", "serve", "--config", "configs/online_inference.yaml"]

