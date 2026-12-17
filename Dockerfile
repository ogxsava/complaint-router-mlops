FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra api --no-install-project
COPY src ./src
RUN uv sync --locked --extra api --no-editable

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN useradd --uid 10001 --no-create-home router
COPY --from=build /app/.venv ./.venv
# The trained model: created by the train step or downloaded from Azure ML
COPY outputs/model.joblib ./model/model.joblib
ARG MODEL_VERSION=local
ARG API_VERSION=dev
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model/model.joblib \
    MODEL_VERSION=$MODEL_VERSION \
    API_VERSION=$API_VERSION
USER 10001
EXPOSE 8000
CMD ["uvicorn", "complaint_router.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
