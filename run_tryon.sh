#!/usr/bin/env bash
# Run the live try-on with Windows Python: WSL cannot access the Windows webcam.
set -e
WIN_PY="/mnt/c/Users/nithi/AppData/Local/Programs/Python/Python310/python.exe"
WIN_DIR="C:/Users/nithi/Desktop/Nithin/DL/FashionNet"
exec "$WIN_PY" "$WIN_DIR/live_tryon.py" "$@"
#@ Dataset copyright
# T G NITHIN
