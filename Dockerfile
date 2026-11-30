# Serves the fine-tuned model in artifacts/minilm-softlabel (about 90 MB).
# Build:  docker build -t softlabel-sexism .
# Run:    docker run -p 8000:8000 softlabel-sexism
FROM python:3.12-slim
WORKDIR /app
# CPU-only PyTorch keeps the image small; override TORCH_INDEX to use another index.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY softlabel ./softlabel
COPY artifacts/minilm-softlabel ./artifacts/minilm-softlabel
EXPOSE 8000
CMD ["uvicorn", "softlabel.service:app", "--host", "0.0.0.0", "--port", "8000"]
