#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir {
class AttentionFusionPass : public Pass {
public:
    string name() const override { return "attention_fusion"; }
    bool run(IRGraph& graph) override;
};
}