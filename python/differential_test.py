#!/usr/bin/env python3
import argparse, json, math, random, struct, subprocess, sys, tempfile
from pathlib import Path
from export_llama_block import export_llama_mlp
def write_f32(path: Path, vals): path.write_bytes(struct.pack(f"<{len(vals)}f", *vals))
def read_f32(path: Path):
    data = path.read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}f", data))
def make_randn(n: int, rng: random.Random, std: float):
    vals = [rng.gauss(0.0, std) for _ in range(n)]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}f", *vals)))
def reference_llama_mlp_torch(B, S, H, I, eps, x, w_norm, w_gate, w_up, w_down):
    import torch, torch.nn.functional as F
    tx = torch.tensor(x, dtype=torch.float32).reshape(B, S, H)
    h = tx * torch.rsqrt(torch.mean(tx * tx, dim=-1, keepdim=True) + eps) * torch.tensor(w_norm, dtype=torch.float32).reshape(H)
    gate = F.silu(torch.matmul(h, torch.tensor(w_gate, dtype=torch.float32).reshape(H, I)))
    up = torch.matmul(h, torch.tensor(w_up, dtype=torch.float32).reshape(H, I))
    return torch.matmul(gate * up, torch.tensor(w_down, dtype=torch.float32).reshape(I, H)).reshape(-1).tolist()
def reference_llama_mlp_oracle(B, S, H, I, eps, x, w_norm, w_gate, w_up, w_down):
    M = B * S
    h = [0.0] * (M * H)
    for row in range(M):
        base = row * H
        inv_rms = 1.0 / math.sqrt(sum(x[base + c] * x[base + c] for c in range(H)) / H + eps)
        for c in range(H): h[base + c] = x[base + c] * inv_rms * w_norm[c]
    swiglu = [0.0] * (M * I)
    for row in range(M):
        hb, sb = row * H, row * I
        for col in range(I):
            g = sum(h[hb + k] * w_gate[k * I + col] for k in range(H))
            u = sum(h[hb + k] * w_up[k * I + col] for k in range(H))
            swiglu[sb + col] = (g / (1.0 + math.exp(-g))) * u
    return [sum(swiglu[row * I + k] * w_down[k * H + col] for k in range(I)) for row in range(M) for col in range(H)]
def run_case(cli_path: Path, name: str, B: int, S: int, H: int, I: int, seed: int, tol: float):
    eps, rng = 1e-6, random.Random(seed)
    x = make_randn(B * S * H, rng, 0.5)
    w_norm = make_randn(H, rng, 1.0)
    w_gate = make_randn(H * I, rng, 1.0 / math.sqrt(H))
    w_up = make_randn(H * I, rng, 1.0 / math.sqrt(H))
    w_down = make_randn(I * H, rng, 1.0 / math.sqrt(I))
    try: ref_out = reference_llama_mlp_torch(B, S, H, I, eps, x, w_norm, w_gate, w_up, w_down)
    except ImportError: ref_out = reference_llama_mlp_oracle(B, S, H, I, eps, x, w_norm, w_gate, w_up, w_down)
    with tempfile.TemporaryDirectory(prefix="fuseir_diff_") as tmpdir:
        tmp = Path(tmpdir)
        graph_path, in_dir, out_path = tmp / "graph.json", tmp / "inputs", tmp / "out.f32"
        graph_path.write_text(json.dumps(export_llama_mlp(B, S, H, I, eps)))
        in_dir.mkdir()
        for fname, buf in [("x.f32", x), ("w_norm.f32", w_norm), ("w_gate.f32", w_gate), ("w_up.f32", w_up), ("w_down.f32", w_down)]: write_f32(in_dir / fname, buf)
        subprocess.run([str(cli_path), "--graph", str(graph_path), "--inputs-dir", str(in_dir), "--output", str(out_path)], check=True)
        actual = read_f32(out_path)
        if len(actual) != len(ref_out): return False
        diff = max(abs(a - r) for a, r in zip(actual, ref_out))
        print(f"{'PASS' if diff < tol else 'FAIL'} {name} ({B},{S},{H}->{I}) max_abs_diff={diff:.3e}")
        return diff < tol
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--tol", type=float, default=1e-4)
    a = p.parse_args()
    cases = [("tiny", 1, 4, 16, 32, 11), ("non_pow2", 1, 7, 23, 47, 22), ("batched", 2, 8, 32, 64, 33), ("medium", 1, 16, 64, 176, 44)]
    if not all(run_case(a.cli, n, B, S, H, I, s, a.tol) for n, B, S, H, I, s in cases): sys.exit(1)
if __name__ == "__main__": main()