"""
cycle_basis_v2.py - 改进版候选环生成，确保秩 >= 环空间维数
"""
import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

from graph.gf2_utils import (
    build_edge_index, cycle_to_vector, cycle_space_dim, GF2Basis
)


@dataclass
class Cycle:
    """表示图中的一个环。"""
    edges: List[Tuple[int, int]]
    weight: float
    vector: np.ndarray
    cycle_id: int = -1

    def __repr__(self):
        return (f"Cycle(id={self.cycle_id}, weight={self.weight:.3f}, "
                f"edges={len(self.edges)}条边)")


def build_candidate_cycles_v2(
    G: nx.Graph,
    weight_attr: str = "weight",
    max_candidates: Optional[int] = None
) -> Tuple[List[Cycle], dict, List[Tuple]]:
    """
    改进版候选环生成：确保候选池的秩 >= 环空间维数
    
    策略：
    1. 首先使用 nx.cycle_basis 生成一组基环（保证秩 = 维数）
    2. 然后使用 Horton 方法生成更多候选环
    3. 确保总候选数不超过 max_candidates
    """
    # 确保边权重存在
    for u, v in G.edges():
        if weight_attr not in G[u][v]:
            G[u][v][weight_attr] = 1.0

    edges_list = list(G.edges())
    m = len(edges_list)
    n = G.number_of_nodes()
    edge_index = build_edge_index(edges_list)

    dim = cycle_space_dim(n, m, nx.number_connected_components(G))

    if dim == 0:
        return [], edge_index, edges_list

    print(f"  [候选环v2] 图: 节点={n}, 边={m}, 环空间维数={dim}")

    raw_cycles: List[Cycle] = []
    basis_checker = GF2Basis(m)
    
    # ========== 步骤1: 使用 nx.cycle_basis 生成基环 ==========
    print(f"  [候选环v2] 步骤1: 使用nx.cycle_basis生成基环...")
    try:
        basis_cycles = nx.cycle_basis(G)
        for cycle_nodes in basis_cycles:
            # 将节点序列转换为边列表
            cycle_edges = []
            for i in range(len(cycle_nodes)):
                u, v = cycle_nodes[i], cycle_nodes[(i+1) % len(cycle_nodes)]
                cycle_edges.append((min(u, v), max(u, v)))
            
            # 构造 GF(2) 向量
            vec = cycle_to_vector(cycle_edges, edge_index, m)
            
            # 检查是否线性无关（应该都是无关的）
            if basis_checker.try_insert(vec):
                # 计算权重
                weight = sum(
                    G[u][w].get(weight_attr, 1.0)
                    for u, w in cycle_edges
                )
                
                raw_cycles.append(Cycle(
                    edges=cycle_edges,
                    weight=weight,
                    vector=vec,
                ))
        
        print(f"  [候选环v2] 基环生成完成: {len(raw_cycles)}个, 秩={basis_checker.rank}")
    except Exception as e:
        print(f"  [候选环v2] nx.cycle_basis失败: {e}")
        import traceback
        traceback.print_exc()

    # ========== 步骤2: 使用Horton方法补充更多候选环 ==========
    remaining_slots = (max_candidates or float('inf')) - len(raw_cycles)
    
    if remaining_slots > 0:
        print(f"  [候选环v2] 步骤2: 使用Horton方法补充{remaining_slots}个候选环...")
        
        # 预计算最短路径
        dist: Dict[int, Dict[int, float]] = {}
        path: Dict[int, Dict[int, List[int]]] = {}

        for s in G.nodes():
            lengths, paths = nx.single_source_dijkstra(G, s, weight=weight_attr)
            dist[s] = lengths
            path[s] = paths

        # 枚举候选环
        for x, y in G.edges():
            for v in G.nodes():
                if x not in dist.get(v, {}) or y not in dist.get(v, {}):
                    continue

                path_vx = path[v].get(x)
                path_vy = path[v].get(y)

                if not path_vx or not path_vy:
                    continue

                node_seq = path_vx + list(reversed(path_vy))

                if len(node_seq) < 4:
                    continue

                # 提取边集合
                cycle_edges = []
                for i in range(len(node_seq) - 1):
                    u, w = node_seq[i], node_seq[i + 1]
                    if u != w:
                        cycle_edges.append((min(u, w), max(u, w)))

                # 去重
                edge_counts: Dict[Tuple, int] = {}
                for e in cycle_edges:
                    edge_counts[e] = edge_counts.get(e, 0) + 1
                cycle_edges_clean = [e for e, cnt in edge_counts.items() if cnt % 2 == 1]

                if len(cycle_edges_clean) < 3:
                    continue

                # 构造 GF(2) 向量
                vec = cycle_to_vector(cycle_edges_clean, edge_index, m)

                if not np.any(vec):
                    continue

                # 检查是否线性无关
                if basis_checker.try_insert(vec):
                    # 计算权重
                    weight = sum(
                        G[u][w].get(weight_attr, 1.0)
                        for u, w in cycle_edges_clean
                    )

                    raw_cycles.append(Cycle(
                        edges=cycle_edges_clean,
                        weight=weight,
                        vector=vec,
                    ))

                    if len(raw_cycles) >= (max_candidates or float('inf')):
                        break
            
            if len(raw_cycles) >= (max_candidates or float('inf')):
                break

    # 按权重排序
    raw_cycles.sort(key=lambda c: c.weight)
    
    # 编号
    for i, cyc in enumerate(raw_cycles):
        cyc.cycle_id = i

    final_rank = basis_checker.rank
    print(f"  [候选环v2] 完成: {len(raw_cycles)}个候选环, 秩={final_rank}/{dim}")
    
    if final_rank < dim:
        print(f"  [警告] 候选池秩({final_rank})仍小于维数({dim})!")

    return raw_cycles, edge_index, edges_list


def greedy_mcb(cycles, n, m, num_components=1):
    """从候选环中贪心选择最小环基"""
    dim = cycle_space_dim(n, m, num_components)
    basis = GF2Basis(m)
    selected = []
    
    for cyc in cycles:
        if basis.try_insert(cyc.vector):
            selected.append(cyc)
        if len(selected) == dim:
            break
    
    return selected
