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
def run_llama_fused_case(cli_path: Path, name: str, B: int, S: int, H: int, I: int, seed: int, tol: float, verbose: bool = True):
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
        out_raw, out_fused = tmp / "raw.f32", tmp / "fused.f32"
        gpath.write_text(json.dumps(export_llama_mlp(B, S, H, I, eps)))
        in_dir.mkdir()
        for fname, buf in [("x.f32", x), ("w_norm.f32", w_norm), ("w_gate.f32", w_gate), ("w_up.f32", w_up), ("w_down.f32", w_down)]: write_f32(in_dir / fname, buf)
        raw_res = subprocess.run([str(cli_path), "--graph", str(gpath), "--inputs-dir", str(in_dir), "--output", str(out_raw), "--stats"], capture_output=True, text=True, check=True)
        fused_res = subprocess.run([str(cli_path), "--graph", str(gpath), "--fuse", "--inputs-dir", str(in_dir), "--output", str(out_fused), "--stats"], capture_output=True, text=True, check=True)
        actual_raw, actual_fused = read_f32(out_raw), read_f32(out_fused)
        diff_raw = max(abs(a - r) for a, r in zip(actual_raw, ref_out))
        diff_fused = max(abs(a - r) for a, r in zip(actual_fused, ref_out))
        diff_rf = max(abs(a - b) for a, b in zip(actual_raw, actual_fused))
        ok = (diff_raw < tol) and (diff_fused < tol) and ("allocs=11" in raw_res.stdout) and ("allocs=4" in fused_res.stdout)
        if verbose or not ok: print(f"{'PASS' if ok else 'FAIL'} {name} ({B},{S},{H}->{I}) diff_fused={diff_fused:.3e} diff_raw_vs_fused={diff_rf:.3e}")
        return ok
def test_dce_pass(cli_path: Path):
    graph = export_llama_mlp(1, 4, 8, 16, 1e-6)
    graph["nodes"].extend([
        {"op": "constant", "output": "dead_const", "inputs": [], "attrs": {"scalar_value": 42.0}},
        {"op": "add", "output": "dead_add", "inputs": ["x", "dead_const"]},
        {"op": "silu", "output": "dead_silu", "inputs": ["dead_add"]},
    ])
    with tempfile.TemporaryDirectory(prefix="fuseir_dce_") as tmpdir:
        gpath = Path(tmpdir) / "dead.json"
        gpath.write_text(json.dumps(graph))
        raw_ir = subprocess.run([str(cli_path), "--graph", str(gpath), "--dump-ir"], capture_output=True, text=True, check=True).stdout
        opt_ir = subprocess.run([str(cli_path), "--graph", str(gpath), "--opt", "--dump-ir"], capture_output=True, text=True, check=True).stdout
        raw_ops = sum(1 for ln in raw_ir.splitlines() if " = " in ln)
        opt_ops = sum(1 for ln in opt_ir.splitlines() if " = " in ln)
        ok = (raw_ops == opt_ops + 3) and ("42" not in opt_ir)
        print(f"{'PASS' if ok else 'FAIL'} dce raw_ops={raw_ops} opt_ops={opt_ops}")
        return ok
def test_const_fold_and_algebraic(cli_path: Path):
    graph = {
        "name": "fold_alg",
        "inputs": [{"name": "x", "shape": [2, 4], "dtype": "f32"}],
        "nodes": [
            {"op": "constant", "output": "c2", "inputs": [], "attrs": {"scalar_value": 2.0}},
            {"op": "constant", "output": "c3", "inputs": [], "attrs": {"scalar_value": 3.0}},
            {"op": "constant", "output": "c5", "inputs": [], "attrs": {"scalar_value": 5.0}},
            {"op": "add", "output": "c23", "inputs": ["c2", "c3"]},
            {"op": "sub", "output": "zero_folded", "inputs": ["c23", "c5"]},
            {"op": "div", "output": "one_folded", "inputs": ["c5", "c5"]},
            {"op": "add", "output": "x_plus_0", "inputs": ["x", "zero_folded"]},
            {"op": "mul", "output": "x_mul_1", "inputs": ["x_plus_0", "one_folded"]},
            {"op": "pow", "output": "x_pow_1", "inputs": ["x_mul_1"], "attrs": {"exponent": 1.0}},
            {"op": "div", "output": "x_div_1", "inputs": ["x_pow_1", "one_folded"]},
            {"op": "add", "output": "out", "inputs": ["x_div_1", "c23"]},
        ],
        "outputs": ["out"],
    }
    x_vals = [1.0, -2.0, 3.5, 0.25, -4.0, 5.0, 6.5, -1.5]
    expected = [v + 5.0 for v in x_vals]
    with tempfile.TemporaryDirectory(prefix="fuseir_fold_") as tmpdir:
        tmp = Path(tmpdir)
        gpath, in_dir, out_path = tmp / "g.json", tmp / "in", tmp / "out.f32"
        gpath.write_text(json.dumps(graph))
        in_dir.mkdir()
        write_f32(in_dir / "x.f32", x_vals)
        raw_ir = subprocess.run([str(cli_path), "--graph", str(gpath), "--dump-ir"], capture_output=True, text=True, check=True).stdout
        opt_ir = subprocess.run([str(cli_path), "--graph", str(gpath), "--opt", "--dump-ir", "--inputs-dir", str(in_dir), "--output", str(out_path)], capture_output=True, text=True, check=True).stdout
        raw_ops = sum(1 for ln in raw_ir.splitlines() if " = " in ln)
        opt_ops = sum(1 for ln in opt_ir.splitlines() if " = " in ln)
        diff = max(abs(a - r) for a, r in zip(read_f32(out_path), expected))
        ok = (raw_ops == 11) and (opt_ops == 2) and (diff < 1e-6)
        print(f"{'PASS' if ok else 'FAIL'} fold_alg raw_ops={raw_ops} opt_ops={opt_ops} max_abs_diff={diff:.3e}")
        return ok
def test_fusion_passes_and_dot(cli_path: Path):
    elem_chain = {
        "name": "elem_chain",
        "inputs": [{"name": "a", "shape": [2, 8], "dtype": "f32"}, {"name": "b", "shape": [8], "dtype": "f32"}],
        "nodes": [
            {"op": "add", "output": "t1", "inputs": ["a", "b"]},
            {"op": "silu", "output": "t2", "inputs": ["t1"]},
            {"op": "mul", "output": "t3", "inputs": ["t2", "b"]},
            {"op": "pow", "output": "out", "inputs": ["t3"], "attrs": {"exponent": 2.0}},
        ],
        "outputs": ["out"],
    }
    mm_bias_silu = {
        "name": "mm_bias_silu",
        "inputs": [{"name": "x", "shape": [3, 5], "dtype": "f32"}, {"name": "w", "shape": [5, 7], "dtype": "f32"}, {"name": "bias", "shape": [7], "dtype": "f32"}],
        "nodes": [
            {"op": "matmul", "output": "mm", "inputs": ["x", "w"]},
            {"op": "add", "output": "biased", "inputs": ["mm", "bias"]},
            {"op": "silu", "output": "out", "inputs": ["biased"]},
        ],
        "outputs": ["out"],
    }
    diamond = {
        "name": "diamond_cycle",
        "inputs": [{"name": "x", "shape": [2, 4], "dtype": "f32"}],
        "nodes": [
            {"op": "pow", "output": "a", "inputs": ["x"], "attrs": {"exponent": 2.0}},
            {"op": "silu", "output": "b", "inputs": ["a"]},
            {"op": "add", "output": "c", "inputs": ["a", "b"]},
        ],
        "outputs": ["c"],
    }
    rng = random.Random(99)
    with tempfile.TemporaryDirectory(prefix="fuseir_fp_") as tmpdir:
        tmp = Path(tmpdir)
        eg, ein, eout = tmp / "elem.json", tmp / "ein", tmp / "eout.f32"
        eg.write_text(json.dumps(elem_chain))
        ein.mkdir()
        a_v, b_v = make_randn(16, rng, 0.7), make_randn(8, rng, 0.7)
        write_f32(ein / "a.f32", a_v)
        write_f32(ein / "b.f32", b_v)
        e_ir = subprocess.run([str(cli_path), "--graph", str(eg), "--fuse", "--dump-ir", "--inputs-dir", str(ein), "--output", str(eout)], capture_output=True, text=True, check=True).stdout
        e_ref = [(((a_v[i] + b_v[i % 8]) / (1.0 + math.exp(-(a_v[i] + b_v[i % 8])))) * b_v[i % 8]) ** 2 for i in range(16)]
        e_diff = max(abs(a - r) for a, r in zip(read_f32(eout), e_ref))
        ok_elem = ("fused_elementwise(" in e_ir) and (sum(1 for l in e_ir.splitlines() if " = " in l) == 1) and (e_diff < 1e-5)
        mg, min_d, mout = tmp / "mm.json", tmp / "min", tmp / "mout.f32"
        mg.write_text(json.dumps(mm_bias_silu))
        min_d.mkdir()
        xv, wv, bv = make_randn(15, rng, 0.5), make_randn(35, rng, 0.5), make_randn(7, rng, 0.5)
        write_f32(min_d / "x.f32", xv)
        write_f32(min_d / "w.f32", wv)
        write_f32(min_d / "bias.f32", bv)
        m_ir = subprocess.run([str(cli_path), "--graph", str(mg), "--fuse", "--dump-ir", "--inputs-dir", str(min_d), "--output", str(mout)], capture_output=True, text=True, check=True).stdout
        m_ref = []
        for i in range(3):
            for j in range(7):
                v = sum(xv[i * 5 + k] * wv[k * 7 + j] for k in range(5)) + bv[j]
                m_ref.append(v / (1.0 + math.exp(-v)))
        m_diff = max(abs(a - r) for a, r in zip(read_f32(mout), m_ref))
        ok_mm = ("fused_matmul_epilogue(" in m_ir) and (sum(1 for l in m_ir.splitlines() if " = " in l) == 1) and (m_diff < 1e-5)
        dg, din, dout = tmp / "dia.json", tmp / "din", tmp / "dout.f32"
        dg.write_text(json.dumps(diamond))
        din.mkdir()
        dx = make_randn(8, rng, 0.8)
        write_f32(din / "x.f32", dx)
        d_rep = subprocess.run([str(cli_path), "--graph", str(dg), "--analyze-fusion"], capture_output=True, text=True, check=True).stdout
        subprocess.run([str(cli_path), "--graph", str(dg), "--fuse", "--inputs-dir", str(din), "--output", str(dout)], check=True)
        d_ref = [(v * v) + ((v * v) / (1.0 + math.exp(-(v * v)))) for v in dx]
        d_diff = max(abs(a - r) for a, r in zip(read_f32(dout), d_ref))
        ok_dia = ("SKIP (cycle_detected)" in d_rep) and (d_diff < 1e-5)
        lg, dot_before, dot_after = tmp / "llama.json", tmp / "before.dot", tmp / "after.dot"
        lg.write_text(json.dumps(export_llama_mlp(1, 8, 16, 32, 1e-6)))
        subprocess.run([str(cli_path), "--graph", str(lg), "--dump-dot", str(dot_before)], check=True)
        subprocess.run([str(cli_path), "--graph", str(lg), "--fuse", "--dump-dot", str(dot_after)], check=True)
        db, da = dot_before.read_text(), dot_after.read_text()
        ok_dot = ("digraph" in db) and ("digraph" in da) and ("fused_rmsnorm" in da) and ("fused_matmul_epilogue" in da) and (da.count(" -> ") < db.count(" -> "))
        ok = ok_elem and ok_mm and ok_dia and ok_dot
        print(f"{'PASS' if ok else 'FAIL'} fusion_suite elem={ok_elem} mm_epilogue={ok_mm} diamond={ok_dia} dot={ok_dot}")
        return ok
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--tol", type=float, default=1e-4)
    a = p.parse_args()
    fixed_cases = [("tiny", 1, 4, 16, 32, 11), ("non_pow2", 1, 7, 23, 47, 22), ("batched", 2, 8, 32, 64, 33), ("medium", 1, 16, 64, 176, 44)]
    rng = random.Random(2026)
    random_shapes = [(f"rand_{k}", rng.choice([1, 2]), rng.randint(1, 12), rng.randint(4, 48), rng.randint(8, 96), 100 + k) for k in range(20)]
    ok = test_dce_pass(a.cli) and test_const_fold_and_algebraic(a.cli) and test_fusion_passes_and_dot(a.cli)
    ok = ok and all(run_llama_fused_case(a.cli, n, B, S, H, I, s, a.tol, verbose=True) for n, B, S, H, I, s in fixed_cases)
    rand_ok = all(run_llama_fused_case(a.cli, n, B, S, H, I, s, a.tol, verbose=False) for n, B, S, H, I, s in random_shapes)
    print(f"{'PASS' if rand_ok else 'FAIL'} llama_fused_20_shapes count={len(random_shapes)}")
    if not (ok and rand_ok): sys.exit(1)
if __name__ == "__main__": main()