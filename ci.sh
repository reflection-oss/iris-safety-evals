#!/usr/bin/env bash
# Validate the installed wheel using the checked-in dependency lock.
set -euo pipefail

# Bazel supplies the uv executable and this script through its runfiles tree.
if [[ -n "${TEST_SRCDIR:-}" ]]; then
  UV_BIN="$TEST_SRCDIR/$1"
  PATH="$(dirname "$UV_BIN"):$PATH"
  export PATH
  cd "$(dirname "$TEST_SRCDIR/$2")"
  shift 2
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
export UV_PROJECT_ENVIRONMENT="$WORK_DIR/.venv"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
WHEEL_DIR="$WORK_DIR/wheels"

uv sync --locked --extra dev --no-editable --python 3.12
uv run --no-sync ruff check --no-cache .
uv run --no-sync ruff format --check --no-cache .
uv run --no-sync pyright --project pyproject.toml src tests
uv build --out-dir "$WHEEL_DIR"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps --reinstall "$WHEEL_DIR"/*.whl
uv run --no-sync pytest -q -p no:cacheprovider tests "$@"

if [[ -n "${REFLECTION_CI_WHEEL_DIR:-}" ]]; then
  mkdir -p "$REFLECTION_CI_WHEEL_DIR"
  cp "$WHEEL_DIR"/*.whl "$WHEEL_DIR"/*.tar.gz "$REFLECTION_CI_WHEEL_DIR/"
fi
