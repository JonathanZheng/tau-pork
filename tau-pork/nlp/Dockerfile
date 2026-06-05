# Dockerfile for the CHEESE submission (cheese.py).
# Model-free BM25 — no vLLM, no torch, no GPU needed. Tiny and fast to build.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

RUN pip install -U pip
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Application code. src/ MUST contain nlp_server.py and cheese.py.
# nlp_server imports `nlp_manager`, so wire cheese.py in as nlp_manager.
COPY src /workspace
RUN cp /workspace/cheese.py /workspace/nlp_manager.py

EXPOSE 5004
CMD ["uvicorn", "nlp_server:app", "--port", "5004", "--host", "0.0.0.0"]
