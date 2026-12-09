# Budget web app image. Build context: the repository root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl sqlite3 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 budget

# Claude Code CLI, used for AI categorization of new rows. It authenticates at
# runtime with CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`); without a
# token the app simply skips AI categorization.
USER budget
RUN curl -fsSL https://claude.ai/install.sh | bash \
 || echo "WARNING: claude CLI install failed; AI categorization will be unavailable"
ENV PATH="/home/budget/.local/bin:${PATH}"

USER root
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[web]"
COPY deploy/entrypoint.sh /usr/local/bin/budget-entrypoint
RUN chmod 0755 /usr/local/bin/budget-entrypoint

USER budget
ENV BUDGET_ROOT=/config \
    BUDGET_DB=/data/budget.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fsS http://localhost:8000/healthz || exit 1
ENTRYPOINT ["budget-entrypoint"]
CMD ["uvicorn", "expense_tracker.web.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
