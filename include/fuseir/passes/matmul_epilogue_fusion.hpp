#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir
{
    class MatMulEpilogueFusionPass : public Pass
    {
    public:
        string name() const override { return "matmul_epilogue_fusion"; }
        bool run(IRGraph &graph) override;
    };
}