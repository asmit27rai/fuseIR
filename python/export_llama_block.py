#!/usr/bin/env python3
import argparse, json
from pathlib import Path
def export_via_torch_fx(batch_size: int, seq_len: int, hidden_dim: int, intermediate_dim: int, eps: float):
    import torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
    class LlamaSwiGLUMLP(nn.Module):
        def __init__(self, eps_val: float):
            super().__init__()
            self.eps = eps_val
        def forward(self, x, w_norm, w_gate, w_up, w_down):
            h = torch.mul(torch.mul(x, torch.rsqrt(torch.add(torch.mean(torch.pow(x, 2.0), dim=-1, keepdim=True), self.eps))), w_norm)
            return torch.matmul(torch.mul(F.silu(torch.matmul(h, w_gate)), torch.matmul(h, w_up)), w_down)
    traced = fx.symbolic_trace(LlamaSwiGLUMLP(eps))
    input_shapes = {"x": [batch_size, seq_len, hidden_dim], "w_norm": [hidden_dim], "w_gate": [hidden_dim, intermediate_dim], "w_up": [hidden_dim, intermediate_dim], "w_down": [intermediate_dim, hidden_dim]}
    graph_json = {"name": "llama_swiglu_mlp", "inputs": [], "nodes": [], "outputs": []}
    const_counter = 0
    def arg_to_sym(arg):
        nonlocal const_counter
        if isinstance(arg, fx.Node): return arg.name
        if isinstance(arg, (int, float)):
            cname = f"const_{const_counter}"
            const_counter += 1
            graph_json["nodes"].append({"op": "constant", "output": cname, "inputs": [], "attrs": {"scalar_value": float(arg)}})
            return cname
        raise ValueError(f"Unsupported FX argument: {arg!r}")
    for node in traced.graph.nodes:
        if node.op == "placeholder": graph_json["inputs"].append({"name": node.name, "shape": input_shapes[node.name], "dtype": "f32"})
        elif node.op == "call_function":
            fn = node.target
            if fn is torch.pow: graph_json["nodes"].append({"op": "pow", "output": node.name, "inputs": [arg_to_sym(node.args[0])], "attrs": {"exponent": float(node.args[1])}})
            elif fn is torch.mean: graph_json["nodes"].append({"op": "mean", "output": node.name, "inputs": [arg_to_sym(node.args[0])], "attrs": {"axis": int(node.kwargs.get("dim", -1)), "keep_dims": bool(node.kwargs.get("keepdim", True))}})
            elif fn is torch.add: graph_json["nodes"].append({"op": "add", "output": node.name, "inputs": [arg_to_sym(node.args[0]), arg_to_sym(node.args[1])]})
            elif fn is torch.rsqrt: graph_json["nodes"].append({"op": "rsqrt", "output": node.name, "inputs": [arg_to_sym(node.args[0])]})
            elif fn is torch.mul: graph_json["nodes"].append({"op": "mul", "output": node.name, "inputs": [arg_to_sym(node.args[0]), arg_to_sym(node.args[1])]})
            elif fn is torch.matmul: graph_json["nodes"].append({"op": "matmul", "output": node.name, "inputs": [arg_to_sym(node.args[0]), arg_to_sym(node.args[1])]})
            elif fn is F.silu: graph_json["nodes"].append({"op": "silu", "output": node.name, "inputs": [arg_to_sym(node.args[0])]})
            else: raise NotImplementedError(f"Unsupported FX op: {fn}")
        elif node.op == "output":
            out_arg = node.args[0]
            if isinstance(out_arg, fx.Node): graph_json["outputs"].append(out_arg.name)
            else: graph_json["outputs"].extend([o.name for o in out_arg])
    return graph_json
def export_structural(batch_size: int, seq_len: int, hidden_dim: int, intermediate_dim: int, eps: float):
    return {
        "name": "llama_swiglu_mlp",
        "inputs": [
            {"name": "x", "shape": [batch_size, seq_len, hidden_dim], "dtype": "f32"},
            {"name": "w_norm", "shape": [hidden_dim], "dtype": "f32"},
            {"name": "w_gate", "shape": [hidden_dim, intermediate_dim], "dtype": "f32"},
            {"name": "w_up", "shape": [hidden_dim, intermediate_dim], "dtype": "f32"},
            {"name": "w_down", "shape": [intermediate_dim, hidden_dim], "dtype": "f32"},
        ],
        "nodes": [
            {"op": "constant", "output": "eps", "inputs": [], "attrs": {"scalar_value": eps}},
            {"op": "pow", "output": "rms_x_sq", "inputs": ["x"], "attrs": {"exponent": 2.0}},
            {"op": "mean", "output": "rms_mean_sq", "inputs": ["rms_x_sq"], "attrs": {"axis": -1, "keep_dims": True}},
            {"op": "add", "output": "rms_var_eps", "inputs": ["rms_mean_sq", "eps"]},
            {"op": "rsqrt", "output": "rms_inv", "inputs": ["rms_var_eps"]},
            {"op": "mul", "output": "rms_normed", "inputs": ["x", "rms_inv"]},
            {"op": "mul", "output": "rms_out", "inputs": ["rms_normed", "w_norm"]},
            {"op": "matmul", "output": "gate_proj", "inputs": ["rms_out", "w_gate"]},
            {"op": "silu", "output": "gate_silu", "inputs": ["gate_proj"]},
            {"op": "matmul", "output": "up_proj", "inputs": ["rms_out", "w_up"]},
            {"op": "mul", "output": "swiglu_mul", "inputs": ["gate_silu", "up_proj"]},
            {"op": "matmul", "output": "down_proj", "inputs": ["swiglu_mul", "w_down"]},
        ],
        "outputs": ["down_proj"],
    }
def export_llama_mlp(batch_size: int, seq_len: int, hidden_dim: int, intermediate_dim: int, eps: float = 1e-6):
    try: return export_via_torch_fx(batch_size, seq_len, hidden_dim, intermediate_dim, eps)
    except ImportError: return export_structural(batch_size, seq_len, hidden_dim, intermediate_dim, eps)
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--intermediate", type=int, default=128)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(export_llama_mlp(a.batch, a.seq_len, a.hidden, a.intermediate, a.eps), indent=2) + "\n")
if __name__ == "__main__": main()