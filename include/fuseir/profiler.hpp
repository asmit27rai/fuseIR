#pragma once
#include <string>
#include "fuseir/executor.hpp"
using namespace std;
namespace fuseir {
string export_chrome_trace_json(const ExecutionStats& stats, const string& process_name = "fuseir");
void save_chrome_trace_file(const ExecutionStats& stats, const string& path, const string& process_name = "fuseir");
}