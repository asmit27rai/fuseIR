#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir {
class AlgebraicSimplifyPass : public Pass {
public:
    string name() const override { return "algebraic_simplify"; }
    bool run(IRGraph& graph) override;
};
}