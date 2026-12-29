#!/usr/bin/env python3
import argparse, json, shutil, struct, subprocess, tempfile
from pathlib import Path
from export_llama_block import export_llama_mlp
def flops_llama_mlp(B, S, H, I):
    M = B * S
    return 3.0 * (2.0 * M * H * I) + 5.0 * M * H + 5.0 * M * I
def parse_ms(out: str):
    for tok in out.split():
        if tok.startswith("time_ms="): return float(tok.split("=")[1])
    return 0.0
def run_profile(cli_path: Path):
    configs = [("llama_1b", 1, 128, 1024, 2816, 5), ("llama_3b", 1, 256, 2048, 5504, 3)]
    for name, B, S, H, I, iters in configs:
        flops = flops_llama_mlp(B, S, H, I)
        with tempfile.TemporaryDirectory(prefix="fuseir_prof_") as td:
            p = Path(td)
            gp, idir = p / "g.json", p / "in"
            idir.mkdir()
            gp.write_text(json.dumps(export_llama_mlp(B, S, H, I, 1e-6)))
            for fn, n in [("x.f32", B * S * H), ("w_norm.f32", H), ("w_gate.f32", H * I), ("w_up.f32", H * I), ("w_down.f32", I * H)]:
                (idir / fn).write_bytes(struct.pack(f"<{n}f", *([0.01] * n)))
            print(f"=== {name} ({B},{S},{H}->{I}) ===")
            modes = [
                ("unfused_1t", ["--threads", "1", "--bench", str(iters)]),
                ("fused_arena_1t", ["--fuse", "--arena", "--threads", "1", "--bench", str(iters)]),
                ("fused_jit_1t", ["--fuse", "--jit", "--threads", "1", "--bench", str(iters)]),
                ("fused_jit_4t", ["--fuse", "--jit", "--threads", "4", "--bench", str(iters)]),
                ("fused_jit_6t", ["--fuse", "--jit", "--threads", "6", "--bench", str(iters)]),
                ("fused_jit_12t", ["--fuse", "--jit", "--threads", "12", "--bench", str(iters)]),
            ]
            for label, flags in modes:
                out = subprocess.run([str(cli_path), "--graph", str(gp), "--inputs-dir", str(idir)] + flags, capture_output=True, text=True, check=True).stdout.strip()
                ms = parse_ms(out)
                gflops = (flops / (ms * 1e-3)) / 1e9 if ms > 0 else 0.0
                print(f"  {label:16s} {out} gflops={gflops:.2f}")
            if name == "llama_1b" and shutil.which("perf"):
                print("=== perf stat (llama_1b, 10 iters, fused+jit+6t) ===")
                pr = subprocess.run(["perf", "stat", "-e", "task-clock,context-switches,page-faults,instructions,cycles,cache-misses", str(cli_path), "--graph", str(gp), "--fuse", "--jit", "--threads", "6", "--inputs-dir", str(idir), "--bench", "10"], capture_output=True, text=True)
                for ln in pr.stderr.splitlines():
                    if ln.strip(): print("  " + ln)
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", type=Path, required=True)
    run_profile(p.parse_args().cli)
if __name__ == "__main__": main()