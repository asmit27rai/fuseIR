import ctypes, json
from pathlib import Path
from export_llama_block import export_llama_mlp
def _load_lib():
    root = Path(__file__).resolve().parent.parent
    for cand in [root / "build" / "libfuseir_c.so", Path("build/libfuseir_c.so")]:
        if cand.exists():
            lib = ctypes.CDLL(str(cand))
            lib.fuseir_compile_json.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.fuseir_compile_json.restype = ctypes.c_void_p
            lib.fuseir_output_numel.argtypes = [ctypes.c_void_p]
            lib.fuseir_output_numel.restype = ctypes.c_int64
            lib.fuseir_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
            lib.fuseir_run.restype = ctypes.c_int
            lib.fuseir_last_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            lib.fuseir_last_stats.restype = ctypes.c_int
            lib.fuseir_measure_ceilings.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
            lib.fuseir_measure_ceilings.restype = None
            lib.fuseir_destroy.argtypes = [ctypes.c_void_p]
            lib.fuseir_destroy.restype = None
            return lib
    raise RuntimeError("libfuseir_c.so not found; build the project first")
_LIB = None
def get_lib():
    global _LIB
    if _LIB is None: _LIB = _load_lib()
    return _LIB
class CompiledGraph:
    def __init__(self, graph_dict: dict, fuse: bool = True, jit: bool = True, threads: int = 0):
        self._lib = get_lib()
        self._handle = self._lib.fuseir_compile_json(json.dumps(graph_dict).encode(), int(fuse), int(jit), int(threads))
        if not self._handle: raise RuntimeError("fuseir_compile_json failed")
        self._out_numel = int(self._lib.fuseir_output_numel(self._handle))
        self._out_buf = (ctypes.c_float * self._out_numel)()
        self._input_names = [inp["name"] for inp in graph_dict["inputs"]]
    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.fuseir_destroy(self._handle)
            self._handle = None
    def run(self, inputs: dict):
        n = len(inputs)
        c_names = (ctypes.c_char_p * n)()
        c_ptrs = (ctypes.POINTER(ctypes.c_float) * n)()
        c_numels = (ctypes.c_int64 * n)()
        keepalive = []
        for idx, (k, vals) in enumerate(inputs.items()):
            arr = vals if isinstance(vals, ctypes.Array) else (ctypes.c_float * len(vals))(*vals)
            keepalive.append(arr)
            c_names[idx] = k.encode()
            c_ptrs[idx] = ctypes.cast(arr, ctypes.POINTER(ctypes.c_float))
            c_numels[idx] = len(arr)
        rc = self._lib.fuseir_run(self._handle, n, c_names, c_ptrs, c_numels, self._out_buf, self._out_numel)
        if rc != 0: raise RuntimeError(f"fuseir_run failed rc={rc}")
        return list(self._out_buf)
    def __call__(self, *args, **kwargs):
        if args:
            if len(args) != len(self._input_names): raise ValueError("Input arity mismatch")
            return self.run(dict(zip(self._input_names, args)))
        return self.run(kwargs)
    def last_stats(self):
        t, a, p, tr = ctypes.c_double(), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
        self._lib.fuseir_last_stats(self._handle, ctypes.byref(t), ctypes.byref(a), ctypes.byref(p), ctypes.byref(tr))
        return {"time_ms": t.value, "allocs": a.value, "peak_bytes": p.value, "traffic_bytes": tr.value}
def compile_graph(graph_dict: dict, fuse: bool = True, jit: bool = True, threads: int = 0) -> CompiledGraph:
    return CompiledGraph(graph_dict, fuse=fuse, jit=jit, threads=threads)
def compile_llama_mlp(batch: int, seq_len: int, hidden: int, intermediate: int, eps: float = 1e-6, fuse: bool = True, jit: bool = True, threads: int = 0) -> CompiledGraph:
    return compile_graph(export_llama_mlp(batch, seq_len, hidden, intermediate, eps), fuse=fuse, jit=jit, threads=threads)
def measure_hardware_ceilings(threads: int = 6):
    gf, bw = ctypes.c_double(), ctypes.c_double()
    get_lib().fuseir_measure_ceilings(int(threads), ctypes.byref(gf), ctypes.byref(bw))
    return {"peak_gflops": gf.value, "peak_gb_per_s": bw.value}