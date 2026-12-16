#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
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

NEED='import fastapi, pydantic, uvicorn, psutil, numpy; from importlib.metadata import version as v; assert int(pydantic.__version__.split(".")[0]) >= 2 and tuple(map(int, v("fastapi").split(".")[:2])) >= (0, 115)'
PY="$ROOT/.venv/bin/python"
if ! { [ -x "$PY" ] && "$PY" -c "$NEED" >/dev/null 2>&1; }; then
  if "$BASE_PY" -c "$NEED" >/dev/null 2>&1; then
    PY="$BASE_PY"
  else
    echo "[InferLab] 准备 Python 依赖（bootstrap --deps-only）..." >&2
    echo "[InferLab] 离线环境请先运行：./inferlab.sh bootstrap --deps-only --offline --from <离线包目录>" >&2
    "$BASE_PY" -m backend.bootstrap --deps-only --quiet
    PY="$ROOT/.venv/bin/python"
  fi
fi

# Compile native C++ hardware probe if g++ or clang++ is available
if [ ! -x "$ROOT/core/bin/inferlab_probe" ] && [ -f "$ROOT/core/inferlab_probe.cpp" ]; then
  CXX="$(command -v g++ || command -v clang++ || true)"
  if [ -n "$CXX" ]; then
    echo "[InferLab] Compiling native hardware probe with $CXX ..."
    mkdir -p "$ROOT/core/bin"
    "$CXX" -O3 -std=c++17 -fopenmp "$ROOT/core/inferlab_probe.cpp" -o "$ROOT/core/bin/inferlab_probe" || true
  fi
fi

# Build frontend bundle if dist is missing and npm is installed. Offline npm failure must not abort:
# the server can still start in API-only (--headless) mode.
if [ ! -f "$ROOT/frontend/dist/index.html" ] && command -v npm >/dev/null 2>&1; then
  echo "[InferLab] Building frontend Web UI ..."
  if ! { npm --prefix "$ROOT/frontend" ci --no-fund --no-audit && npm --prefix "$ROOT/frontend" run build; }; then
    echo "[InferLab] 前端构建失败（可能无网络或缺少依赖），将改用 API 模式启动。" >&2
  fi
fi

ARGS=("$@")
if [ ! -f "$ROOT/frontend/dist/index.html" ]; then
  echo "[InferLab] 前端未构建：本次以 API 模式启动（--headless）。需要网页界面请先构建 frontend。" >&2
  case " ${ARGS[*]-} " in
    *" --headless "*) ;;
    *) ARGS+=(--headless) ;;
  esac
fi

if [ -z "${INFERLAB_BENCH:-}" ] && ! compgen -G "$ROOT/.tools/*/llama-bench" >/dev/null 2>&1 \
   && ! command -v llama-bench >/dev/null 2>&1; then
  echo "[InferLab] 提示：未找到 llama-bench；服务器自检会提示后端未就绪。请先运行 ./inferlab.sh bootstrap。" >&2
fi

echo "[InferLab] Starting server (remote access requires --host 0.0.0.0 --allow-remote; prefer SSH tunneling) ..."
exec "$PY" -m backend.server "${ARGS[@]}"
