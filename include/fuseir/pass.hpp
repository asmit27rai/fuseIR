#pragma once
#include <memory>
#include <string>
#include <vector>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
class Pass {
public:
    virtual ~Pass() = default;
    virtual string name() const = 0;
    virtual bool run(IRGraph& graph) = 0;
};
class PassManager {
public:
    void add_pass(unique_ptr<Pass> pass);
    bool run(IRGraph& graph, bool verify_after_each = true) const;
    size_t size() const { return passes_.size(); }
private:
    vector<unique_ptr<Pass>> passes_;
};
}