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
def run_llama_case(cli_path: Path, name: str, B: int, S: int, H: int, I: int, seed: int, tol: float, verbose: bool = True, use_jit: bool = True):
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
        gpath, in_dir = tmp / "graph.json", tmp / "inputs"
        out_raw, out_opt = tmp / "raw.f32", tmp / "opt.f32"
        gpath.write_text(json.dumps(export_llama_mlp(B, S, H, I, eps)))
        in_dir.mkdir()
        for fname, buf in [("x.f32", x), ("w_norm.f32", w_norm), ("w_gate.f32", w_gate), ("w_up.f32", w_up), ("w_down.f32", w_down)]: write_f32(in_dir / fname, buf)
        raw_res = subprocess.run([str(cli_path), "--graph", str(gpath), "--inputs-dir", str(in_dir), "--output", str(out_raw), "--stats"], capture_output=True, text=True, check=True)
        cmd = [str(cli_path), "--graph", str(gpath), "--fuse", "--arena", "--inputs-dir", str(in_dir), "--output", str(out_opt), "--stats"]
        if use_jit: cmd.append("--jit")
        opt_res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        diff_raw = max(abs(a - r) for a, r in zip(read_f32(out_raw), ref_out))
        diff_opt = max(abs(a - r) for a, r in zip(read_f32(out_opt), ref_out))
        ok = (diff_raw < tol) and (diff_opt < tol) and ("allocs=11" in raw_res.stdout) and ("allocs=0" in opt_res.stdout)
        if verbose or not ok: print(f"{'PASS' if ok else 'FAIL'} {name} ({B},{S},{H}->{I}) diff={diff_opt:.3e} stats=({opt_res.stdout.strip()})")
        return ok
def test_attention_fusion(cli_path: Path):
    B, S, D = 2, 12, 16
    scale = 1.0 / math.sqrt(D)
    graph = {
        "name": "attn_score",
        "inputs": [{"name": "q", "shape": [B, S, D], "dtype": "f32"}, {"name": "kt", "shape": [B, D, S], "dtype": "f32"}],
        "nodes": [
            {"op": "constant", "output": "scale", "inputs": [], "attrs": {"scalar_value": scale}},
            {"op": "matmul", "output": "qk", "inputs": ["q", "kt"]},
            {"op": "mul", "output": "scaled", "inputs": ["qk", "scale"]},
            {"op": "softmax", "output": "probs", "inputs": ["scaled"], "attrs": {"axis": -1}},
        ],
        "outputs": ["probs"],
    }
    rng = random.Random(77)
    q = make_randn(B * S * D, rng, 0.5)
    kt = make_randn(B * D * S, rng, 0.5)
    ref = []
    for b in range(B):
        for i in range(S):
            row = [sum(q[(b * S + i) * D + k] * kt[(b * D + k) * S + j] for k in range(D)) * scale for j in range(S)]
            mx = max(row)
            ex = [math.exp(v - mx) for v in row]
            s = sum(ex)
            ref.extend([v / s for v in ex])
    with tempfile.TemporaryDirectory(prefix="fuseir_attn_") as tmpdir:
        tmp = Path(tmpdir)
        gp, idir, outp = tmp / "a.json", tmp / "in", tmp / "out.f32"
        gp.write_text(json.dumps(graph))
        idir.mkdir()
        write_f32(idir / "q.f32", q)
        write_f32(idir / "kt.f32", kt)
        ir_out = subprocess.run([str(cli_path), "--graph", str(gp), "--fuse", "--arena", "--dump-ir", "--inputs-dir", str(idir), "--output", str(outp), "--stats"], capture_output=True, text=True, check=True).stdout
        diff = max(abs(a - r) for a, r in zip(read_f32(outp), ref))
        ok = ("fused_attention_score(" in ir_out) and ("allocs=0" in ir_out) and (diff < 1e-5)
        print(f"{'PASS' if ok else 'FAIL'} attention_fusion diff={diff:.3e}")
        return ok
def test_jit_elem_and_cache(cli_path: Path):
    graph = {
        "name": "elem_jit",
        "inputs": [{"name": "a", "shape": [4, 32], "dtype": "f32"}, {"name": "b", "shape": [4, 32], "dtype": "f32"}],
        "nodes": [
            {"op": "add", "output": "t1", "inputs": ["a", "b"]},
            {"op": "silu", "output": "t2", "inputs": ["t1"]},
            {"op": "mul", "output": "t3", "inputs": ["t2", "b"]},
            {"op": "pow", "output": "out", "inputs": ["t3"], "attrs": {"exponent": 2.0}},
        ],
        "outputs": ["out"],
    }
    rng = random.Random(55)
    av, bv = make_randn(128, rng, 0.7), make_randn(128, rng, 0.7)
    ref = [(((av[i] + bv[i]) / (1.0 + math.exp(-(av[i] + bv[i])))) * bv[i]) ** 2 for i in range(128)]
    with tempfile.TemporaryDirectory(prefix="fuseir_jit_") as tmpdir:
        tmp = Path(tmpdir)
        gp, idir, out1, out2 = tmp / "e.json", tmp / "in", tmp / "o1.f32", tmp / "o2.f32"
        gp.write_text(json.dumps(graph))
        idir.mkdir()
        write_f32(idir / "a.f32", av)
        write_f32(idir / "b.f32", bv)
        r1 = subprocess.run([str(cli_path), "--graph", str(gp), "--fuse", "--jit", "--inputs-dir", str(idir), "--output", str(out1), "--stats"], capture_output=True, text=True, check=True).stdout
        r2 = subprocess.run([str(cli_path), "--graph", str(gp), "--fuse", "--jit", "--inputs-dir", str(idir), "--output", str(out2), "--stats"], capture_output=True, text=True, check=True).stdout
        diff = max(abs(a - r) for a, r in zip(read_f32(out2), ref))
        ok = (diff < 1e-4) and ("jit_disk_hits=1" in r2) and ("allocs=0" in r1)
        print(f"{'PASS' if ok else 'FAIL'} jit_elem_cache diff={diff:.3e} run2=({r2.strip()})")
        return ok
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--tol", type=float, default=1e-4)
    a = p.parse_args()
    fixed_cases = [("tiny", 1, 4, 16, 32, 11), ("non_pow2", 1, 7, 23, 47, 22), ("batched", 2, 8, 32, 64, 33), ("medium", 1, 16, 64, 176, 44)]
    rng = random.Random(2026)
    random_shapes = [(f"rand_{k}", rng.choice([1, 2]), rng.randint(1, 16), rng.randint(4, 72), rng.randint(8, 112), 100 + k) for k in range(20)]
    ok = test_attention_fusion(a.cli) and test_jit_elem_and_cache(a.cli)
    ok = ok and all(run_llama_case(a.cli, n, B, S, H, I, s, a.tol, verbose=True, use_jit=True) for n, B, S, H, I, s in fixed_cases)
    rand_ok = all(run_llama_case(a.cli, n, B, S, H, I, s, a.tol, verbose=False, use_jit=True) for n, B, S, H, I, s in random_shapes)
    print(f"{'PASS' if rand_ok else 'FAIL'} llama_fused_arena_jit_20_shapes count={len(random_shapes)}")
    if not (ok and rand_ok): sys.exit(1)
if __name__ == "__main__": main()