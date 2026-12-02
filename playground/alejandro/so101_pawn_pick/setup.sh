#!/usr/bin/env bash
# Create a Python environment in .venv/ and install what the scripts need.
#   ./setup.sh
# Then, in every new terminal:  source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
    echo "Using uv to make .venv with Python 3.12 ..."
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
else
    PY=""
    for candidate in python3.12 python3.13 python3; do
        if command -v "$candidate" >/dev/null 2>&1 &&
            "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
            PY="$candidate"
            break
        fi
    done
    if [ -z "$PY" ]; then
        echo "Python 3.12 or newer is needed and was not found."
        echo "Easiest fix: install uv (https://docs.astral.sh/uv/), then run ./setup.sh again:"
        echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
    echo "Using $PY ($("$PY" --version)) to make .venv ..."
    "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

if [ "$(uname -s)" = "Linux" ] && ! id -nG | grep -qw dialout; then
    echo
    echo "Linux: your user is not in the 'dialout' group, so it cannot open the arm's serial port."
    echo "    sudo usermod -aG dialout \$USER     (then log out and back in)"
fi

echo
echo "Done. In each new terminal, start with:"
echo "    source .venv/bin/activate"
