#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir
{
    class ElementwiseFusionPass : public Pass
    {
    public:
        string name() const override { return "elementwise_fusion"; }
        bool run(IRGraph &graph) override;
    };
}