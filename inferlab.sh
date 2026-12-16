#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

BASE_PY="${PYTHON_BIN:-}"
if [ -z "$BASE_PY" ]; then
  if command -v python3 >/dev/null 2>&1; then
    BASE_PY="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    BASE_PY="$(command -v python)"
  fi
fi
if [ -z "$BASE_PY" ]; then
  echo "[InferLab] 未找到 python3/python，请先安装 Python 3.10 或更高版本。" >&2
  exit 1
fi

if [ "${1:-}" = "bootstrap" ]; then
  shift
  exec "$BASE_PY" -m backend.bootstrap "$@"
fi

# Same requirements as backend/bootstrap.py MIN_DEPS: imports plus minimum versions.
NEED='import fastapi, pydantic, uvicorn, psutil, numpy; from importlib.metadata import version as v; assert int(pydantic.__version__.split(".")[0]) >= 2 and tuple(map(int, v("fastapi").split(".")[:2])) >= (0, 115)'
VENV_PY="$ROOT/.venv/bin/python"

if [ -x "$VENV_PY" ] && "$VENV_PY" -c "$NEED" >/dev/null 2>&1; then
  exec "$VENV_PY" -m backend.cli "$@"
fi

if "$BASE_PY" -c "$NEED" >/dev/null 2>&1; then
  exec "$BASE_PY" -m backend.cli "$@"
fi

echo "[InferLab] 首次运行，正在准备 Python 环境（bootstrap --deps-only）..." >&2
echo "[InferLab] 若服务器无法访问 PyPI，可先运行：./inferlab.sh bootstrap --deps-only --offline --from <含 wheels/ 的离线包目录>" >&2
"$BASE_PY" -m backend.bootstrap --deps-only --quiet

if [ -x "$VENV_PY" ]; then
  exec "$VENV_PY" -m backend.cli "$@"
fi
exec "$BASE_PY" -m backend.cli "$@"
