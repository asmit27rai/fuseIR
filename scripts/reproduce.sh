#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/fuseir_fuzz --count 1000 --jit
python3 -B python/differential_test.py --cli ./build/fuseir_cli
PYTHONPATH=python python3 -B python/example_llama_mlp.py
PYTHONPATH=python python3 -B python/roofline.py --threads 6 --out assets/roofline.svg
python3 -B python/profile_suite.py --cli ./build/fuseir_cli