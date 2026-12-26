#pragma once
#include <string>
#include <vector>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
struct VerificationResult {
    bool ok = true;
    vector<string> errors;
    string summary() const;
};
VerificationResult verify_ir(const IRGraph& graph);
void verify_ir_or_throw(const IRGraph& graph);
}