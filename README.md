# FuseIR

A C++20 tensor graph compiler and runtime targeting LLM Transformer workloads (`RMSNorm + SwiGLU MLP`).

## Build & Run

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python3 python/differential_test.py --cli ./build/fuseir_cli
```
