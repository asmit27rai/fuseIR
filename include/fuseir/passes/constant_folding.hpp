#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir {
class ConstantFoldingPass : public Pass {
public:
    string name() const override { return "constant_folding"; }
    bool run(IRGraph& graph) override;
};
}