#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash build.sh -p:SharpBindLocalWheel=true
python -m pip install --no-index --find-links bindings/dist --force-reinstall --no-deps hnswindex
python bindings/tests/smoke.py
