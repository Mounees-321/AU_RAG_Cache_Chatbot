FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
RUN chown app /app
USER app
ENV PATH=/home/app/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed

COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Bake the models into the image so a cold start downloads nothing
COPY embeddings.py .
RUN python -c "import embeddings; embeddings.embed(['warm up'])" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY --chown=app . .

# Ship with a knowledge base so the first visitor doesn't wait for a scrape.
# If the site is unreachable at build time, the app keeps trying at runtime.
RUN python knowledge.py || echo "Knowledge base not built; will retry at startup"

EXPOSE 8000
# One worker on purpose: see main.py
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
