#!/bin/sh
# Turn AI categorization on only when the claude CLI and a token are present.
set -e
if [ -z "${BUDGET_LLM:-}" ]; then
  if command -v claude >/dev/null 2>&1 && [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
    export BUDGET_LLM=claude
  else
    export BUDGET_LLM=none
  fi
fi
echo "budget: AI categorization = ${BUDGET_LLM}"
exec "$@"
