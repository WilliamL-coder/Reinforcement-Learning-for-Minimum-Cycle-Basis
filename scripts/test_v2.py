#!/usr/bin/env python3
"""测试改进版候选环生成"""
import sys
sys.path.insert(0, '.')
import networkx as nx
from mcb_rl.graph.cycle_basis_v2 import build_candidate_cycles_v2
from mcb_rl.graph.graph_generator import generate_er_graph

# 测试100节点图
print('测试100节点ER图...')
while True:
    G = generate_er_graph(n=100, p=0.08, seed=42)
    if nx.is_connected(G):
        break

print(f'图信息: 节点={G.number_of_nodes()}, 边={G.number_of_edges()}')
dim = G.number_of_edges() - G.number_of_nodes() + 1
print(f'环空间维数: {dim}')

# 生成候选环
cycles, edge_index, edges_list = build_candidate_cycles_v2(G, max_candidates=2000)
print(f'\n最终: {len(cycles)}个候选环')

# 验证秩
from mcb_rl.graph.gf2_utils import GF2Basis
basis = GF2Basis(len(edges_list))
for c in cycles:
    basis.try_insert(c.vector)
print(f'实际秩: {basis.rank()}/{dim}')
