FROM python:3.11-slim

# HF Spaces runs as non-root user 1000
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
# Add isolated venv to PATH
ENV PATH="/app/.venv/bin:$PATH"

# Install dependencies
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache

# Copy source
COPY meeting_notes_env.py .
COPY inference.py .
COPY openenv.yaml .
COPY server/ ./server/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

# Run the server script using system Python which points to the venv
CMD ["python", "-m", "server.app"]
