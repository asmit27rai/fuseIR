#!/usr/bin/env python3
import argparse, ctypes, math, statistics
from pathlib import Path
import fuseir
from export_llama_block import export_llama_mlp
def bench_graph(graph_dict, buffers, fuse, jit, threads, iters):
    fn = fuseir.compile_graph(graph_dict, fuse=fuse, jit=jit, threads=threads)
    fn.run(buffers)
    times = []
    st = {}
    for _ in range(iters):
        fn.run(buffers)
        st = fn.last_stats()
        times.append(st["time_ms"])
    return statistics.median(times), st
def render_roofline_svg(out_path: Path, peak_gf: float, peak_bw: float, points: list):
    W, H, ml, mr, mt, mb = 820, 480, 75, 35, 45, 65
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 0.05, 512.0
    ymin, ymax = 0.5, max(1024.0, peak_gf * 1.5)
    lx = lambda v: ml + pw * (math.log10(max(v, xmin)) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin))
    ly = lambda v: mt + ph * (1.0 - (math.log10(max(v, ymin)) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)))
    ridge = peak_gf / peak_bw
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:monospace">']
    lines.append(f'<text x="{W/2:.1f}" y="26" fill="#f8fafc" font-size="15" font-weight="bold" text-anchor="middle">FuseIR Empirical Roofline Model (Peak {peak_gf:.0f} GFLOP/s, BW {peak_bw:.1f} GB/s, Ridge {ridge:.1f} FLOP/B)</text>')
    for xv in [0.1, 1, 10, 100]:
        x = lx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt+ph+18}" fill="#94a3b8" font-size="11" text-anchor="middle">{xv}</text>')
    for yv in [1, 10, 100, 500]:
        if yv <= ymax:
            y = ly(yv)
            lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
            lines.append(f'<text x="{ml-10}" y="{y+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{yv}</text>')
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#475569" stroke-width="1.5"/>')
    lines.append(f'<text x="{ml+pw/2:.1f}" y="{H-18}" fill="#cbd5e1" font-size="12" text-anchor="middle">Arithmetic Intensity (FLOPs / Byte)</text>')
    lines.append(f'<text x="20" y="{mt+ph/2:.1f}" fill="#cbd5e1" font-size="12" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2:.1f})">Performance (GFLOP/s)</text>')
    y0 = max(ymin, peak_bw * xmin)
    x0 = max(xmin, ymin / peak_bw)
    lines.append(f'<polyline points="{lx(x0):.1f},{ly(y0):.1f} {lx(ridge):.1f},{ly(peak_gf):.1f} {lx(xmax):.1f},{ly(peak_gf):.1f}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>')
    lines.append(f'<line x1="{lx(ridge):.1f}" y1="{ly(peak_gf):.1f}" x2="{lx(ridge):.1f}" y2="{mt+ph}" stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="1"/>')
    colors = ["#f87171", "#34d399", "#fbbf24", "#a78bfa", "#22d3ee"]
    for idx, (label, ai, gf) in enumerate(points):
        col = colors[idx % len(colors)]
        px, py = lx(ai), ly(gf)
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<text x="{px+9:.1f}" y="{py+4:.1f}" fill="{col}" font-size="11">{label} ({gf:.1f} GF/s, AI={ai:.2f})</text>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("build/roofline.svg"))
    a = p.parse_args()
    ceil = fuseir.measure_hardware_ceilings(a.threads)
    peak_gf, peak_bw = ceil["peak_gflops"], ceil["peak_gb_per_s"]
    print(f"hardware threads={a.threads} peak_gflops={peak_gf:.2f} peak_gb_per_s={peak_bw:.2f} ridge_ai={peak_gf / peak_bw:.2f}")
    B, S, H, I = 1, 256, 2048, 5504
    rms_graph = {
        "name": "rmsnorm",
        "inputs": [{"name": "x", "shape": [B, S, H], "dtype": "f32"}, {"name": "w_norm", "shape": [H], "dtype": "f32"}],
        "nodes": [
            {"op": "constant", "output": "eps", "inputs": [], "attrs": {"scalar_value": 1e-6}},
            {"op": "pow", "output": "x2", "inputs": ["x"], "attrs": {"exponent": 2.0}},
            {"op": "mean", "output": "m", "inputs": ["x2"], "attrs": {"axis": -1, "keep_dims": True}},
            {"op": "add", "output": "v", "inputs": ["m", "eps"]},
            {"op": "rsqrt", "output": "ir", "inputs": ["v"]},
            {"op": "mul", "output": "xn", "inputs": ["x", "ir"]},
            {"op": "mul", "output": "out", "inputs": ["xn", "w_norm"]},
        ],
        "outputs": ["out"],
    }
    x_buf = (ctypes.c_float * (B * S * H))(*([0.01] * (B * S * H)))
    wn_buf = (ctypes.c_float * H)(*([1.0] * H))
    wg_buf = (ctypes.c_float * (H * I))(*([0.01] * (H * I)))
    wu_buf = (ctypes.c_float * (H * I))(*([0.01] * (H * I)))
    wd_buf = (ctypes.c_float * (I * H))(*([0.01] * (I * H)))
    rms_flops = 5.0 * B * S * H
    t_ru, st_ru = bench_graph(rms_graph, {"x": x_buf, "w_norm": wn_buf}, fuse=False, jit=False, threads=a.threads, iters=10)
    t_rf, st_rf = bench_graph(rms_graph, {"x": x_buf, "w_norm": wn_buf}, fuse=True, jit=True, threads=a.threads, iters=10)
    mlp_graph = export_llama_mlp(B, S, H, I, 1e-6)
    mlp_flops = 3.0 * (2.0 * B * S * H * I) + 5.0 * B * S * H + 5.0 * B * S * I
    mlp_in = {"x": x_buf, "w_norm": wn_buf, "w_gate": wg_buf, "w_up": wu_buf, "w_down": wd_buf}
    t_mu, st_mu = bench_graph(mlp_graph, mlp_in, fuse=False, jit=False, threads=a.threads, iters=3)
    t_mf, st_mf = bench_graph(mlp_graph, mlp_in, fuse=True, jit=True, threads=a.threads, iters=3)
    points = [
        ("RMSNorm unfused", rms_flops / st_ru["traffic_bytes"], (rms_flops / (t_ru * 1e-3)) / 1e9),
        ("RMSNorm fused",   rms_flops / st_rf["traffic_bytes"], (rms_flops / (t_rf * 1e-3)) / 1e9),
        ("Llama3B unfused", mlp_flops / st_mu["traffic_bytes"], (mlp_flops / (t_mu * 1e-3)) / 1e9),
        ("Llama3B fused+JIT", mlp_flops / st_mf["traffic_bytes"], (mlp_flops / (t_mf * 1e-3)) / 1e9),
    ]
    for lbl, ai, gf in points:
        bound = "memory-bound" if ai < (peak_gf / peak_bw) else "compute-bound"
        print(f"  {lbl:20s} ai={ai:6.2f} FLOP/B  perf={gf:7.2f} GFLOP/s  ({bound})")
    render_roofline_svg(a.out, peak_gf, peak_bw, points)
if __name__ == "__main__": main()