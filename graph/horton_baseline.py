"""
horton_baseline.py
==================
Horton（1987）最小环基精确算法实现。

算法流程：
  1. 构建候选环集合（O(mn) 个候选环）—— 调用 cycle_basis.py
  2. 将候选环按权重从小到大排序
  3. 贪心选取线性无关环，直到填满环空间维数

时间复杂度：O(m³ + m²n log n)（含最短路预计算）
空间复杂度：O(m²n)

注意：这是论文中的 baseline 对比算法，也是训练数据的"标准答案"来源。
"""

import time
import networkx as nx
from typing import List, Tuple
from dataclasses import dataclass

from graph.gf2_utils import cycle_space_dim
from graph.cycle_basis import Cycle, build_candidate_cycles, greedy_mcb


@dataclass
class MCBResult:
    """最小环基求解结果。"""
    basis: List[Cycle]           # 选出的环基
    total_weight: float          # 环基总权重
    cycle_space_dim: int         # 环空间维数
    num_candidates: int          # 候选环总数
    solve_time: float            # 求解耗时（秒）
    is_optimal: bool = True      # 是否精确最优（Horton 算法始终为 True）

    def __repr__(self):
        return (
            f"MCBResult(\n"
            f"  total_weight={self.total_weight:.4f},\n"
            f"  dim={self.cycle_space_dim},\n"
            f"  basis_size={len(self.basis)},\n"
            f"  candidates={self.num_candidates},\n"
            f"  time={self.solve_time:.4f}s\n"
            f")"
        )

    def summary(self) -> str:
        lines = [f"最小环基求解结果（Horton 精确算法）"]
        lines.append(f"  环空间维数  : {self.cycle_space_dim}")
        lines.append(f"  候选环数量  : {self.num_candidates}")
        lines.append(f"  环基大小    : {len(self.basis)}")
        lines.append(f"  环基总权重  : {self.total_weight:.4f}")
        lines.append(f"  求解耗时    : {self.solve_time*1000:.2f} ms")
        for i, cyc in enumerate(self.basis):
            lines.append(f"  环[{i}] weight={cyc.weight:.3f}, edges={cyc.edges}")
        return "\n".join(lines)


def horton_mcb(
    G: nx.Graph,
    weight_attr: str = "weight"
) -> MCBResult:
    """
    Horton 最小环基精确算法。

    Parameters
    ----------
    G           : nx.Graph  输入无向图（建议预先设置边权重）
    weight_attr : str       边权重属性名

    Returns
    -------
    MCBResult  求解结果
    """
    t0 = time.time()

    n = G.number_of_nodes()
    m = G.number_of_edges()
    c = nx.number_connected_components(G)
    dim = cycle_space_dim(n, m, c)

    if dim == 0:
        return MCBResult(
            basis=[], total_weight=0.0,
            cycle_space_dim=0, num_candidates=0,
            solve_time=time.time() - t0
        )

    # Step 1: 构建候选环集合（已按权重排序）
    candidates, edge_index, edges_list = build_candidate_cycles(
        G, weight_attr=weight_attr, deduplicate=True
    )

    # Step 2: 贪心选取最小权重线性无关环（即 Horton 算法核心）
    basis_cycles = greedy_mcb(candidates, n, m, c)

    total_weight = sum(cyc.weight for cyc in basis_cycles)
    solve_time = time.time() - t0

    return MCBResult(
        basis=basis_cycles,
        total_weight=total_weight,
        cycle_space_dim=dim,
        num_candidates=len(candidates),
        solve_time=solve_time,
        is_optimal=True
    )


def verify_against_networkx(G: nx.Graph, result: MCBResult,
                             weight_attr: str = "weight",
                             tol: float = 1e-6) -> bool:
    """
    将 Horton 算法结果与 NetworkX 内置的最小环基（minimum_cycle_basis）对比。
    NetworkX 的实现基于 de Pina 算法，可作为独立验证。

    Returns True 如果两者总权重一致（在 tol 误差内）。
    """
    try:
        nx_basis = nx.minimum_cycle_basis(G, weight=weight_attr)
        nx_weight = sum(
            sum(G[u][v].get(weight_attr, 1.0) for u, v in
                zip(cyc, cyc[1:] + [cyc[0]]))
            for cyc in nx_basis
        )
        match = abs(result.total_weight - nx_weight) < tol
        return match, nx_weight
    except Exception as e:
        return False, -1.0


# 单元测试

if __name__ == "__main__":
    import random

    print("=" * 55)
    print("horton_baseline.py 单元测试")
    print("=" * 55)

    print("\n[测试1] 三角形图")
    G1 = nx.cycle_graph(3)
    for u, v in G1.edges():
        G1[u][v]["weight"] = 1.0

    r1 = horton_mcb(G1)
    print(r1.summary())
    assert len(r1.basis) == 1
    assert abs(r1.total_weight - 3.0) < 1e-6
    print("  ✓ 结果正确")

    print("\n[测试2] 四节点图（5条边，维数=2）")
    G2 = nx.Graph()
    G2.add_edges_from([(0,1,{"weight":1}),(1,2,{"weight":1}),
                       (2,3,{"weight":1}),(0,3,{"weight":1}),
                       (0,2,{"weight":3})])

    r2 = horton_mcb(G2)
    print(r2.summary())
    assert len(r2.basis) == 2
    # 最优应选两个三角形（各3条边权=5），不选外环（权=4）+三角形（3）
    # 实际最优：两个三角形 weight=3+3=6 vs 外环+三角形 weight=4+... 取决于图结构
    print(f"  总权重: {r2.total_weight:.3f}")

    # 与 NetworkX 验证
    match, nx_w = verify_against_networkx(G2, r2)
    print(f"  与 NetworkX 对比: 本算法={r2.total_weight:.3f}, NX={nx_w:.3f}, 一致={match}")

    print("\n[测试3] Petersen 图（10节点15边，维数=6）")
    G3 = nx.petersen_graph()
    for u, v in G3.edges():
        G3[u][v]["weight"] = 1.0

    r3 = horton_mcb(G3)
    print(r3.summary())
    assert r3.cycle_space_dim == 6
    assert len(r3.basis) == 6
    match3, nx_w3 = verify_against_networkx(G3, r3)
    print(f"  与 NetworkX 对比: 本算法={r3.total_weight:.3f}, NX={nx_w3:.3f}, 一致={match3}")

    print("\n[测试4] 随机 ER 图 G(15, 0.35)，带随机边权")
    random.seed(2024)
    G4 = nx.erdos_renyi_graph(15, 0.35, seed=2024)
    # 保证连通
    while not nx.is_connected(G4):
        G4 = nx.erdos_renyi_graph(15, 0.35, seed=random.randint(0, 9999))
    for u, v in G4.edges():
        G4[u][v]["weight"] = round(random.uniform(1.0, 10.0), 2)

    r4 = horton_mcb(G4)
    print(r4.summary())
    match4, nx_w4 = verify_against_networkx(G4, r4)
    print(f"  与 NetworkX 对比: 本算法={r4.total_weight:.3f}, NX={nx_w4:.3f}, 一致={match4}")
    assert match4, f"结果与 NetworkX 不一致！本算法={r4.total_weight:.3f}, NX={nx_w4:.3f}"
    print("  ✓ 与 NetworkX 结果一致，精确性验证通过")

    print("\n[测试5] 性能测试：G(30, 0.3)")
    G5 = nx.erdos_renyi_graph(30, 0.3, seed=42)
    while not nx.is_connected(G5):
        G5 = nx.erdos_renyi_graph(30, 0.3, seed=random.randint(0, 9999))
    for u, v in G5.edges():
        G5[u][v]["weight"] = round(random.uniform(1.0, 5.0), 2)

    r5 = horton_mcb(G5)
    print(f"  节点={G5.number_of_nodes()}, 边={G5.number_of_edges()}, "
          f"维数={r5.cycle_space_dim}, 候选环={r5.num_candidates}, "
          f"耗时={r5.solve_time*1000:.1f}ms, 总权重={r5.total_weight:.3f}")

    match5, nx_w5 = verify_against_networkx(G5, r5)
    print(f"  与 NetworkX 对比: 一致={match5}  (本={r5.total_weight:.3f}, NX={nx_w5:.3f})")

    print("\n✓ 所有测试通过")
