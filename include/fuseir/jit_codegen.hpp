#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
enum class JitInputMode : uint8_t { Contiguous = 0, Scalar = 1, BroadcastLastDim = 2 };
using JitElemFn = void (*)(const float* const* inputs, float* out, int64_t total);
using JitEpilogueFn = void (*)(float* c_inout, const float* const* extras, int64_t rows, int64_t N);
struct JitStats {
    size_t mem_hits = 0;
    size_t disk_hits = 0;
    size_t compiles = 0;
    double compile_time_ms = 0.0;
};
class JitCompiler {
public:
    static JitCompiler& instance();
    ~JitCompiler();
    uint64_t hash_kernel(uint8_t kind, const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes) const;
    string emit_elementwise_source(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes, const string& sym_name) const;
    string emit_epilogue_source(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& extra_modes, const string& sym_name) const;
    JitElemFn compile_elementwise(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& modes);
    JitEpilogueFn compile_epilogue(const vector<FusedSubOp>& fused_ops, const vector<JitInputMode>& extra_modes);
    const JitStats& stats() const { return stats_; }
    void set_cache_dir(const string& dir) { cache_dir_ = dir; }
private:
    JitCompiler();
    void* get_or_compile(uint64_t key, const string& sym_name, const string& src);
    string cache_dir_;
    unordered_map<uint64_t, void*> fn_cache_;
    vector<void*> dl_handles_;
    JitStats stats_;
};
}