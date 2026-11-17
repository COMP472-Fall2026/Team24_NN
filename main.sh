#! /usr/bin/bash
set -xeuo pipefail

echo hello

bsdtar -xvf data/comp-472-project-fall-2026-concordia.zip -C data
uv run scripts/bronze.py
uv run scripts/send_kaggle.py
