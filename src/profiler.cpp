#include "fuseir/profiler.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
using namespace std;
namespace fuseir {
string export_chrome_trace_json(const ExecutionStats& stats, const string& process_name) {
    ostringstream oss;
    oss << fixed << setprecision(3);
    oss << "{\"traceEvents\":[";
    oss << "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"args\":{\"name\":\"" << process_name << "\"}}";
    for (const auto& op : stats.op_profiles) {
        string cat = (op.op == OpType::FusedElementwise || op.op == OpType::FusedRMSNorm || op.op == OpType::FusedMatMulEpilogue || op.op == OpType::FusedAttentionScore) ? "fused" : "op";
        oss << ",{\"name\":\"" << op_type_to_string(op.op) << "_%" << op.output_id << "\",\"cat\":\"" << cat << "\",\"ph\":\"X\",\"ts\":" << op.start_us << ",\"dur\":" << op.duration_us << ",\"pid\":1,\"tid\":1,\"args\":{\"bytes_read\":" << op.bytes_read << ",\"bytes_written\":" << op.bytes_written << ",\"bytes_alloc\":" << op.bytes_allocated << "}}";
    }
    oss << "],\"displayTimeUnit\":\"ms\"}";
    return oss.str();
}
void save_chrome_trace_file(const ExecutionStats& stats, const string& path, const string& process_name) {
    ofstream ofs(path);
    if (!ofs) throw runtime_error("Failed to open trace file: " + path);
    ofs << export_chrome_trace_json(stats, process_name);
}
}