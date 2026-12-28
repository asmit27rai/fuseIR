#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir
{
    class RMSNormFusionPass : public Pass
    {
    public:
        string name() const override { return "rmsnorm_fusion"; }
        bool run(IRGraph &graph) override;
    };
}