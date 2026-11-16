#! /usr/bin/bash
set -xeuo pipefail

echo hello
/usr/bin/bsdtar -xzvf data/comp-472-project-fall-2026-concordia.zip -C data
