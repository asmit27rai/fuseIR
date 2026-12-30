#!/usr/bin/env python3
import ctypes
import fuseir
def main():
    B, S, H, I = 1, 128, 512, 1376
    fn = fuseir.compile_llama_mlp(B, S, H, I, fuse=True, jit=True, threads=6)
    x = (ctypes.c_float * (B * S * H))(*([0.01] * (B * S * H)))
    w_norm = (ctypes.c_float * H)(*([1.0] * H))
    w_gate = (ctypes.c_float * (H * I))(*([0.01] * (H * I)))
    w_up = (ctypes.c_float * (H * I))(*([0.01] * (H * I)))
    w_down = (ctypes.c_float * (I * H))(*([0.01] * (I * H)))
    out = fn(x, w_norm, w_gate, w_up, w_down)
    st = fn.last_stats()
    print(f"out_len={len(out)} out0={out[0]:.6f} time_ms={st['time_ms']:.2f} allocs={st['allocs']} peak_mb={st['peak_bytes'] / 1048576.0:.2f}")
if __name__ == "__main__": main()