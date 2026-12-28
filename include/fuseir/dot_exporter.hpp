#pragma once
#include <string>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir
{
    string export_graph_to_dot(const IRGraph &graph);
    void save_graph_to_dot_file(const IRGraph &graph, const string &path);
}