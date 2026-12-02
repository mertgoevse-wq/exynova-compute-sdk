#!/usr/bin/env sh
# ExyNova Phase 13 Linux / Android Termux CLI setup (zero-GPL, zero root required)
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
echo "[exynova] Installing Termux / Linux runtime checks from: $REPO_DIR"

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
  echo "[exynova] Python 3 not found. On Termux run: pkg update && pkg install -y python numpy git" >&2
  exit 1
fi

PY_BIN="$(command -v python3 || command -v python)"
"$PY_BIN" -c "import sys; assert sys.version_info >= (3, 10), f'Python >=3.10 required, got {sys.version}'"
if ! "$PY_BIN" -c "import numpy" >/dev/null 2>&1; then
  echo "[exynova] numpy not detected; install with 'pkg install python-numpy' (Termux) or 'pip install numpy'." >&2
  exit 1
fi

mkdir -p "$HOME/.local/bin"
WRAPPER="$HOME/.local/bin/exynova"
cat > "$WRAPPER" << EOF
#!/usr/bin/env sh
export PYTHONPATH="$REPO_DIR:\${PYTHONPATH:-}"
exec "$PY_BIN" "$REPO_DIR/apps/cli/exynova_cli.py" "\$@"
EOF
chmod +x "$WRAPPER"

echo "[exynova] Running doctor + release audit..."
PYTHONPATH="$REPO_DIR" "$PY_BIN" "$REPO_DIR/apps/cli/exynova_cli.py" doctor
PYTHONPATH="$REPO_DIR" "$PY_BIN" "$REPO_DIR/tools/release_audit.py" --json
echo "[exynova] Ready. Add '\$HOME/.local/bin' to PATH and run: exynova doctor"
