# FuseIR

C++20 tensor graph compiler, static memory planner, and JIT runtime for LLM Transformer blocks (`RMSNorm + SwiGLU MLP` and `Scaled Dot-Product Attention`).

## Pipeline
- **IR & Verification:** SSA `IRGraph`, Kahn topological sort, shape inference, MLIR-style IR printer, always-on verifier.
- **Optimization & Fusion:** Constant Folding, Algebraic Simplification, DCE, RMSNorm Fusion, Attention Score Fusion, Elementwise Chain Fusion, MatMul Epilogue Fusion.
- **Memory & Runtime:** Liveness analysis + static memory arena (`0` runtime `malloc`), `64x64x64` cache-tiled B-packed `4x16` AVX2 FMA GEMM, OpenMP, and FNV-1a cached `clang++`/`dlopen` JIT codegen.
- **Tooling:** C ABI + Python bindings (`libfuseir_c.so`), Graphviz DOT export, Perfetto Chrome Trace JSON, and randomized DAG fuzzer.

## Fusion Example (Llama SwiGLU MLP)
| Before Fusion (`12` ops, `11` allocs) | After Fusion (`4` ops, `0` allocs) |
| :---: | :---: |
| ![Before Fusion](assets/before_fusion.svg) | ![After Fusion](assets/after_fusion.svg) |

## Benchmarks (AMD Ryzen 5 5600H, 6 Physical Cores, AVX2 + FMA)
| Workload | Mode | Median Latency | Throughput | Allocs | Peak Mem |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Llama-1B (1,128,1024->2816)` | Naive Unfused (`1t`) | `3,901.20 ms` | `0.57 GFLOP/s` | `11` | `7.50 MB` |
| `Llama-1B (1,128,1024->2816)` | Fused + Arena + JIT (`6t`) | `10.95 ms` | `202.47 GFLOP/s` | `0` | `3.25 MB` |
| `Llama-3B (1,256,2048->5504)` | Unfused AVX2 (`1t`) | `255.00 ms` | `67.94 GFLOP/s` | `11` | `29.50 MB` |
| `Llama-3B (1,256,2048->5504)` | Fused + Arena + JIT (`6t`) | `49.04 ms` | `353.26 GFLOP/s` | `0` | `12.75 MB` |

- **Fuzzer & Sanitizers:** `1,000/1,000` random DAGs passed (`worst_diff = 9.54e-07`, `allocs = 0`), `250/250` passed under ASan + UBSan.

## Build & Run
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
./scripts/reproduce.sh
```

### Python API
```python
import fuseir
fn = fuseir.compile_llama_mlp(1, 128, 512, 1376, fuse=True, jit=True, threads=6)
out = fn(x, w_norm, w_gate, w_up, w_down)
```

### CLI
```bash
./build/fuseir_cli --graph model.json --fuse --jit --threads 6 --inputs-dir ./in --trace trace.json --stats
```

Thanks
