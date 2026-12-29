#include "fuseir/jit_codegen.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
using namespace std;
namespace fuseir {
namespace {
uint64_t fnv_mix(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 1099511628211ULL;
}
string emit_sub_op_expr(const FusedSubOp& sub, const vector<string>& vars) {
    switch (sub.op) {
        case OpType::Add: return "(" + vars[sub.inputs[0]] + " + " + vars[sub.inputs[1]] + ")";
        case OpType::Sub: return "(" + vars[sub.inputs[0]] + " - " + vars[sub.inputs[1]] + ")";
        case OpType::Mul: return "(" + vars[sub.inputs[0]] + " * " + vars[sub.inputs[1]] + ")";
        case OpType::Div: return "(" + vars[sub.inputs[0]] + " / " + vars[sub.inputs[1]] + ")";
        case OpType::SiLU: return "(" + vars[sub.inputs[0]] + " / (1.0f + expf(-" + vars[sub.inputs[0]] + ")))";
        case OpType::Pow: {
            if (sub.exponent == 2.0f) return "(" + vars[sub.inputs[0]] + " * " + vars[sub.inputs[0]] + ")";
            ostringstream os; os << "powf(" << vars[sub.inputs[0]] << ", " << setprecision(9) << sub.exponent << "f)";
            return os.str();
        }
        case OpType::Rsqrt: return "(1.0f / sqrtf(" + vars[sub.inputs[0]] + "))";
        default: throw logic_error("Unsupported op in JIT emitter");
    }
}
string hex_key(uint64_t h) {
    ostringstream oss;
    oss << hex << setw(16) << setfill('0') << h;
    return oss.str();
}
}
JitCompiler::JitCompiler() : cache_dir_("/tmp/fuseir_jit_cache") { filesystem::create_directories(cache_dir_); }
JitCompiler::~JitCompiler() { for (void* h : dl_handles_) if (h) dlclose(h); }
JitCompiler& JitCompiler::instance() { static JitCompiler inst; return inst; }
uint64_t JitCompiler::hash_kernel(uint8_t kind, const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes) const {
    uint64_t h = 14695981039346656037ULL;
    h = fnv_mix(h, 2ULL);
    h = fnv_mix(h, kind);
    h = fnv_mix(h, modes.size());
    for (auto m : modes) h = fnv_mix(h, static_cast<uint64_t>(m));
    h = fnv_mix(h, fused_ops.size());
    for (const auto& s : fused_ops) {
        h = fnv_mix(h, static_cast<uint64_t>(s.op));
        uint32_t exp_bits = 0;
        memcpy(&exp_bits, &s.exponent, sizeof(float));
        h = fnv_mix(h, exp_bits);
        h = fnv_mix(h, s.inputs.size());
        for (uint32_t idx : s.inputs) h = fnv_mix(h, idx);
    }
    return h;
}
string JitCompiler::emit_elementwise_source(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes, const string& sym_name) const {
    ostringstream os;
    os << "#include <cmath>\n#include <cstdint>\n";
    os << "extern \"C\" void " << sym_name << "(const float* const* inputs, float* __restrict__ out, int64_t total) {\n";
    for (size_t i = 0; i < modes.size(); ++i) os << "  const float* __restrict__ p" << i << " = inputs[" << i << "];\n";
    os << "  #pragma omp parallel for schedule(static) if(total >= 16384)\n";
    os << "  for (int64_t i = 0; i < total; ++i) {\n";
    vector<string> vars;
    for (size_t i = 0; i < modes.size(); ++i) {
        string v = "in" + to_string(i);
        os << "    float " << v << " = p" << i << (modes[i] == JitInputMode::Scalar ? "[0];\n" : "[i];\n");
        vars.push_back(v);
    }
    for (size_t k = 0; k < fused_ops.size(); ++k) {
        string v = "t" + to_string(k);
        os << "    float " << v << " = " << emit_sub_op_expr(fused_ops[k], vars) << ";\n";
        vars.push_back(v);
    }
    os << "    out[i] = " << vars.back() << ";\n  }\n}\n";
    return os.str();
}
string JitCompiler::emit_epilogue_source(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& extra_modes, const string& sym_name) const {
    ostringstream os;
    os << "#include <cmath>\n#include <cstdint>\n";
    os << "extern \"C\" void " << sym_name << "(float* __restrict__ c_inout, const float* const* extras, int64_t rows, int64_t N) {\n";
    for (size_t i = 0; i < extra_modes.size(); ++i) os << "  const float* __restrict__ e" << i << " = extras[" << i << "];\n";
    os << "  #pragma omp parallel for schedule(static) if(rows * N >= 16384)\n";
    os << "  for (int64_t r = 0; r < rows; ++r) {\n";
    os << "    int64_t row_off = r * N;\n";
    os << "    for (int64_t j = 0; j < N; ++j) {\n";
    os << "      int64_t flat = row_off + j;\n";
    vector<string> vars;
    os << "      float in0 = c_inout[flat];\n";
    vars.push_back("in0");
    for (size_t i = 0; i < extra_modes.size(); ++i) {
        string v = "in" + to_string(i + 1);
        string idx = (extra_modes[i] == JitInputMode::Contiguous) ? "[flat]" : (extra_modes[i] == JitInputMode::Scalar ? "[0]" : "[j]");
        os << "      float " << v << " = e" << i << idx << ";\n";
        vars.push_back(v);
    }
    for (size_t k = 0; k < fused_ops.size(); ++k) {
        string v = "t" + to_string(k);
        os << "      float " << v << " = " << emit_sub_op_expr(fused_ops[k], vars) << ";\n";
        vars.push_back(v);
    }
    os << "      c_inout[flat] = " << vars.back() << ";\n    }\n  }\n}\n";
    return os.str();
}
void* JitCompiler::get_or_compile(uint64_t key, const string& sym_name, const string& src) {
    auto it = fn_cache_.find(key);
    if (it != fn_cache_.end()) { stats_.mem_hits++; return it->second; }
    filesystem::create_directories(cache_dir_);
    string base = cache_dir_ + "/k_" + hex_key(key);
    string cpp_path = base + ".cpp";
    string so_path = base + ".so";
    if (filesystem::exists(so_path)) {
        stats_.disk_hits++;
    } else {
        auto t0 = chrono::steady_clock::now();
        { ofstream ofs(cpp_path); if (!ofs) throw runtime_error("Failed to write JIT source: " + cpp_path); ofs << src; }
        string cmd = "clang++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o \"" + so_path + "\" \"" + cpp_path + "\" 2>/dev/null || g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o \"" + so_path + "\" \"" + cpp_path + "\"";
        if (system(cmd.c_str()) != 0) throw runtime_error("JIT compilation failed for " + sym_name);
        stats_.compiles++;
        stats_.compile_time_ms += chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    }
    void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw runtime_error(string("dlopen failed: ") + dlerror());
    void* sym = dlsym(handle, sym_name.c_str());
    if (!sym) { dlclose(handle); throw runtime_error(string("dlsym failed: ") + dlerror()); }
    dl_handles_.push_back(handle);
    fn_cache_[key] = sym;
    return sym;
}
JitElemFn JitCompiler::compile_elementwise(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes) {
    uint64_t key = hash_kernel(1, fused_ops, modes);
    string sym = "fuseir_elem_" + hex_key(key);
    return reinterpret_cast<JitElemFn>(get_or_compile(key, sym, emit_elementwise_source(fused_ops, modes, sym)));
}
JitEpilogueFn JitCompiler::compile_epilogue(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& extra_modes) {
    uint64_t key = hash_kernel(2, fused_ops, extra_modes);
    string sym = "fuseir_epil_" + hex_key(key);
    return reinterpret_cast<JitEpilogueFn>(get_or_compile(key, sym, emit_epilogue_source(fused_ops, extra_modes, sym)));
}
}