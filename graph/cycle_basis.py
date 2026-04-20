"""
cycle_basis.py
==============
候选环集合（Candidate Cycle Set）的构建。

核心思路（来自 Horton 算法）：
  对图中每个节点 v 和每条边 (x, y)，构造候选环：
      C(v, x, y) = shortest_path(v → x) + edge(x, y) + shortest_path(y → v)
  所有候选环中包含了最小环基的所有可能成员。

候选环总数上界：O(m * n)，对于小/中规模图完全可行。

本模块输出：
  CandidateCycles：包含候选环的边集合、权重、GF(2)向量表示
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
    edges: List[Tuple[int, int]]      # 环包含的边列表
    weight: float                     # 环的总权重（边权之和）
    vector: np.ndarray                # GF(2) 边向量，shape=(m,)
    cycle_id: int = -1                # 在候选集合中的编号

    def __repr__(self):
        return (f"Cycle(id={self.cycle_id}, weight={self.weight:.3f}, "
                f"edges={self.edges})")


def build_candidate_cycles(
    G: nx.Graph,
    weight_attr: str = "weight",
    deduplicate: bool = True,
    max_candidates: Optional[int] = None
) -> Tuple[List[Cycle], dict, List[Tuple]]:
    """
    基于 Horton 候选集思路，枚举图 G 中所有候选环。

    Parameters
    ----------
    G             : nx.Graph  输入图（无向带权图；若无权重属性则默认边权为 1）
    weight_attr   : str       边权重属性名
    deduplicate   : bool      是否对相同边集合的环去重（True 推荐）
    max_candidates: int|None  候选环数量上限（None = 不限制）

    Returns
    -------
    cycles     : List[Cycle]      候选环列表，按权重从小到大排序
    edge_index : dict             边到索引的映射 {(u,v): idx}
    edges_list : List[Tuple]      图的边列表（固定顺序）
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

    # 预计算所有节点对之间的最短路径和路径本身
    # dist[s][t] = 最短路径长度, path[s][t] = 路径节点列表
    dist: Dict[int, Dict[int, float]] = {}
    path: Dict[int, Dict[int, List[int]]] = {}

    for s in G.nodes():
        lengths, paths = nx.single_source_dijkstra(G, s, weight=weight_attr)
        dist[s] = lengths
        path[s] = paths

    # 枚举候选环：对每个节点 v 和每条边 (x, y)
    seen_vectors = set()   # 用于去重（用 tuple 表示向量）
    raw_cycles: List[Cycle] = []

    for x, y in G.edges():
        for v in G.nodes():
            # v 必须能到达 x 和 y
            if x not in dist.get(v, {}) or y not in dist.get(v, {}):
                continue

            # 构造候选环：path(v→x) + edge(x,y) + path(y→v)
            # path[v][x] = [v, ..., x]
            # path[v][y] = [v, ..., y]，reversed = [y, ..., v]
            path_vx = path[v].get(x)   # v → x
            path_vy = path[v].get(y)   # v → y

            if not path_vx or not path_vy:
                continue

            # 节点序列：v→x, edge x-y, y→v（reversed path_vy）
            # 完整节点序列（首尾都是 v，构成环）
            node_seq = path_vx + list(reversed(path_vy))
            # node_seq = [v,...,x, y,...,v]，首尾相同，中间构成环

            if len(node_seq) < 4:   # 至少需要3条不同边
                continue

            # 提取边集合（含首尾闭合边 x-y 已通过 reversed 拼接体现）
            cycle_edges = []
            for i in range(len(node_seq) - 1):
                u, w = node_seq[i], node_seq[i + 1]
                if u != w:
                    cycle_edges.append((min(u, w), max(u, w)))

            # 用 XOR 计数去重：出现偶数次的边抵消（路径重叠部分）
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

            # 去重
            if deduplicate:
                vec_key = tuple(vec.tolist())
                if vec_key in seen_vectors:
                    continue
                seen_vectors.add(vec_key)

            # 计算环权重
            weight = sum(
                G[u][w].get(weight_attr, 1.0)
                for u, w in cycle_edges_clean
            )

            raw_cycles.append(Cycle(
                edges=cycle_edges_clean,
                weight=weight,
                vector=vec,
            ))

            if max_candidates and len(raw_cycles) >= max_candidates:
                break
        if max_candidates and len(raw_cycles) >= max_candidates:
            break

    # 按权重排序
    raw_cycles.sort(key=lambda c: c.weight)

    # 编号
    for i, cyc in enumerate(raw_cycles):
        cyc.cycle_id = i

    # 【新增】检查候选池的秩是否足够，如果不足则补充
    dim = cycle_space_dim(n, m, nx.number_connected_components(G))
    basis_checker = GF2Basis(m)
    current_rank = 0
    for cyc in raw_cycles:
        if basis_checker.try_insert(cyc.vector):
            current_rank += 1
    
    # 如果秩不足，使用 networkx 的 cycle_basis 补充
    if current_rank < dim and len(raw_cycles) < (max_candidates or float('inf')):
        print(f"  候选池秩不足: {current_rank}/{dim}, 开始补充...")
        
        # 使用 networkx 的 cycle_basis 获取一组基环
        try:
            basis_cycles = nx.cycle_basis(G)
            for cycle_nodes in basis_cycles:
                if len(raw_cycles) >= max_candidates:
                    break
                
                # 将节点序列转换为边列表
                cycle_edges = []
                for i in range(len(cycle_nodes)):
                    u, v = cycle_nodes[i], cycle_nodes[(i+1) % len(cycle_nodes)]
                    cycle_edges.append((min(u, v), max(u, v)))
                
                # 构造 GF(2) 向量
                vec = cycle_to_vector(cycle_edges, edge_index, m)
                
                # 检查是否线性无关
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
                    current_rank += 1
                    
                    if current_rank >= dim:
                        break
        except Exception as e:
            print(f"  补充候选环时出错: {e}")
    
    # 如果仍然不足，随机游走生成更多环
    import random
    random.seed(42)
    attempts = 0
    max_attempts = 1000
    
    while current_rank < dim and len(raw_cycles) < (max_candidates or float('inf')) and attempts < max_attempts:
        attempts += 1
        
        # 随机选择一条边
        if len(edges_list) == 0:
            break
        
        u, v = random.choice(edges_list)
        
        # 尝试找一条替代路径
        try:
            # 临时移除这条边
            G_temp = G.copy()
            G_temp.remove_edge(u, v)
            
            # 检查是否仍然连通
            if nx.has_path(G_temp, u, v):
                # 找最短替代路径
                path = nx.shortest_path(G_temp, u, v, weight=weight_attr)
                
                # 构造环
                cycle_edges = [(min(u, v), max(u, v))]
                for i in range(len(path) - 1):
                    a, b = path[i], path[i+1]
                    cycle_edges.append((min(a, b), max(a, b)))
                
                # 构造 GF(2) 向量
                vec = cycle_to_vector(cycle_edges, edge_index, m)
                
                # 检查是否线性无关
                if basis_checker.try_insert(vec):
                    # 计算权重
                    weight = sum(
                        G[a][b].get(weight_attr, 1.0)
                        for a, b in cycle_edges
                    )
                    
                    raw_cycles.append(Cycle(
                        edges=cycle_edges,
                        weight=weight,
                        vector=vec,
                    ))
                    current_rank += 1
        except:
            pass
    
    # 重新排序和编号
    raw_cycles.sort(key=lambda c: c.weight)
    for i, cyc in enumerate(raw_cycles):
        cyc.cycle_id = i
    
    print(f"  候选环生成完成: {len(raw_cycles)} 个, 秩: {current_rank}/{dim}")

    return raw_cycles, edge_index, edges_list


def greedy_mcb(cycles: List[Cycle], n: int, m: int,
               num_components: int = 1) -> List[Cycle]:
    """
    贪心最小环基：候选环已按权重排序，依次尝试插入，
    保持线性无关性，直到填满环空间维数为止。

    Parameters
    ----------
    cycles         : List[Cycle]  候选环（已排序）
    n, m           : int          图的节点数、边数
    num_components : int          连通分量数

    Returns
    -------
    basis : List[Cycle]  选出的环基
    """
    dim = cycle_space_dim(n, m, num_components)
    basis = GF2Basis(m)
    selected: List[Cycle] = []

    for cyc in cycles:
        if basis.try_insert(cyc.vector):
            selected.append(cyc)
        if len(selected) == dim:
            break

    return selected


# 单元测试

if __name__ == "__main__":
    print("=" * 55)
    print("cycle_basis.py 单元测试")
    print("=" * 55)

    print("\n[测试1] 三角形图（3节点3边，维数=1）")
    G1 = nx.cycle_graph(3)
    for u, v in G1.edges():
        G1[u][v]["weight"] = 1.0

    cycles1, ei1, el1 = build_candidate_cycles(G1)
    print(f"  候选环数量: {len(cycles1)}")
    for c in cycles1:
        print(f"    {c}")

    basis1 = greedy_mcb(cycles1, G1.number_of_nodes(), G1.number_of_edges())
    print(f"  贪心环基（期望1个环）: {basis1}")
    assert len(basis1) == 1, "三角形环基维数应为1"

    print("\n[测试2] 四节点完全图 K4 的子图（4节点5边，维数=2）")
    G2 = nx.Graph()
    G2.add_edges_from([(0,1),(1,2),(2,3),(0,3),(0,2)],weight=1.0)

    cycles2, ei2, el2 = build_candidate_cycles(G2)
    print(f"  候选环数量: {len(cycles2)}")
    for c in cycles2:
        print(f"    {c}")

    basis2 = greedy_mcb(cycles2, G2.number_of_nodes(), G2.number_of_edges())
    total_w2 = sum(c.weight for c in basis2)
    print(f"  贪心环基（期望2个环）: {len(basis2)} 个，总权重: {total_w2}")
    assert len(basis2) == 2

    print("\n[测试3] 带权图（验证按权重升序排列）")
    G3 = nx.Graph()
    G3.add_edge(0, 1, weight=1.0)
    G3.add_edge(1, 2, weight=2.0)
    G3.add_edge(2, 3, weight=1.0)
    G3.add_edge(0, 3, weight=1.0)
    G3.add_edge(0, 2, weight=3.0)  # 对角线较重

    cycles3, _, _ = build_candidate_cycles(G3)
    weights = [c.weight for c in cycles3]
    print(f"  候选环权重序列: {weights}")
    assert weights == sorted(weights), "候选环应按权重升序排列"
    print("  ✓ 权重排序正确")

    print("\n[测试4] 随机 Erdős-Rényi 图 G(10, 0.4)")
    import random
    random.seed(42)
    G4 = nx.erdos_renyi_graph(10, 0.4, seed=42)
    for u, v in G4.edges():
        G4[u][v]["weight"] = round(random.uniform(1.0, 5.0), 2)

    n4, m4 = G4.number_of_nodes(), G4.number_of_edges()
    c4 = nx.number_connected_components(G4)
    dim4 = cycle_space_dim(n4, m4, c4)

    cycles4, _, _ = build_candidate_cycles(G4)
    basis4 = greedy_mcb(cycles4, n4, m4, c4)
    total_w4 = sum(c.weight for c in basis4)

    print(f"  节点={n4}, 边={m4}, 连通分量={c4}, 环空间维数={dim4}")
    print(f"  候选环数量: {len(cycles4)}")
    print(f"  贪心环基: {len(basis4)} 个环，总权重: {total_w4:.3f}")
    assert len(basis4) == dim4, f"环基大小应等于环空间维数 {dim4}"
    print(f"  ✓ 环基大小正确 (={dim4})")

    print("\n✓ 所有测试通过")
