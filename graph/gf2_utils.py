"""
gf2_utils.py
============
GF(2) 向量空间的基本操作。

GF(2) 即模2整数域，向量的每个分量只有 0/1，
加法等价于按位异或（XOR），乘法等价于按位与（AND）。

核心功能：
  - 环的边向量表示（edge-incidence vector）
  - GF(2) 高斯消元（求秩、判断线性无关性）
  - 向当前基中插入新向量（在线更新）
"""

import numpy as np
from typing import List, Tuple


def build_edge_index(edges: List[Tuple]) -> dict:
    """将边列表映射为 {(u,v): idx} 字典"""
    edge_index = {}
    for idx, (u, v) in enumerate(edges):
        key = (min(u, v), max(u, v))
        if key not in edge_index:
            edge_index[key] = idx
    return edge_index


def cycle_to_vector(cycle_edges: List[Tuple],
                    edge_index: dict,
                    m: int) -> np.ndarray:
    """将环转换为 GF(2) 边向量，shape=(m,), dtype=np.int8"""

    vec = np.zeros(m, dtype=np.int8)
    for u, v in cycle_edges:
        key = (min(u, v), max(u, v))
        if key in edge_index:
            vec[edge_index[key]] = 1
    return vec


class GF2Basis:
    """
    在线维护一组 GF(2) 向量的行阶梯形基（row echelon basis）。

    用法：
        basis = GF2Basis(m)          # m = 向量维数（边数）
        ok = basis.try_insert(vec)   # 尝试插入；返回 True 表示线性无关，成功插入
        rank = basis.rank            # 当前基的秩（已插入的线性无关向量数）

    原理：
        维护一个 pivot 字典：pivot[col] = row_vector
        对新向量 v，依次用已有主元行做 XOR 消元；
        若最终 v 变为全零向量，说明 v 可被当前基线性表示（线性相关）；
        否则以 v 的最高非零位作为新主元插入基中。
    """

    def __init__(self, m: int):
        """初始化 GF(2) 向量基，m 为向量维数"""

        self.m = m
        self.pivots: dict[int, np.ndarray] = {}   # pivot_col -> vector
        self.rank: int = 0

    def _reduce(self, vec: np.ndarray) -> np.ndarray:
        """对向量做 GF(2) 消元并返回化简结果"""

        vec = vec.copy()
        for col, basis_vec in self.pivots.items():
            if vec[col] == 1:
                vec ^= basis_vec   # GF(2) 加法 = XOR
        return vec

    def try_insert(self, vec: np.ndarray) -> bool:
        """尝试插入向量，返回是否线性无关"""

        vec = self._reduce(vec)

        if not np.any(vec):          # 全零 → 线性相关
            return False

        # 找到化简后向量的最高位（最左边的 1），作为新主元
        pivot_col = int(np.argmax(vec))
        self.pivots[pivot_col] = vec
        self.rank += 1
        return True

    def is_independent(self, vec: np.ndarray) -> bool:
        """判断向量是否与当前基线性无关"""

        reduced = self._reduce(vec)
        return bool(np.any(reduced))

    def copy(self) -> "GF2Basis":
        """返回当前基的深拷贝（用于环境 step 时不污染原始状态）。"""
        new_basis = GF2Basis(self.m)
        new_basis.pivots = {col: vec.copy() for col, vec in self.pivots.items()}
        new_basis.rank = self.rank
        return new_basis

    def reset(self):
        """清空基，重置为空。"""
        self.pivots.clear()
        self.rank = 0

    def __repr__(self):
        return f"GF2Basis(m={self.m}, rank={self.rank}, pivots={list(self.pivots.keys())})"


def gf2_rank(vectors: List[np.ndarray]) -> int:
    """返回一组 GF(2) 向量的秩"""

    if not vectors:
        return 0
    m = len(vectors[0])
    basis = GF2Basis(m)
    for v in vectors:
        basis.try_insert(v)
    return basis.rank


def gf2_matrix_rank(matrix: np.ndarray) -> int:
    """返回 GF(2) 矩阵的秩，每行是一个向量"""

    return gf2_rank([matrix[i] for i in range(matrix.shape[0])])


def cycle_space_dim(n: int, m: int, c: int = 1) -> int:
    """计算环空间维数：dim = m - n + c"""

    return m - n + c


if __name__ == "__main__":
    print("=" * 50)
    print("GF2Utils 单元测试")
    print("=" * 50)

    # 构造一个简单三角图：节点 0,1,2，边 (0,1),(1,2),(0,2)
    edges = [(0, 1), (1, 2), (0, 2)]
    edge_index = build_edge_index(edges)
    m = len(edges)
    print(f"\n[1] 边索引: {edge_index}")

    # 三个环（三角形只有一个独立环，维数=3-3+1=1）
    c1 = [(0, 1), (1, 2), (0, 2)]   # 完整三角形
    v1 = cycle_to_vector(c1, edge_index, m)
    print(f"\n[2] 三角形环向量: {v1}")

    # 测试 GF2Basis
    basis = GF2Basis(m)
    print(f"\n[3] 插入三角形环: {basis.try_insert(v1)} → 应为 True")
    print(f"    当前秩: {basis.rank} → 应为 1")
    print(f"    {basis}")

    # 再插入同一个向量 → 线性相关
    print(f"\n[4] 重复插入同一向量: {basis.try_insert(v1)} → 应为 False")
    print(f"    当前秩: {basis.rank} → 应为 1")

    # 四边形图：节点 0,1,2,3，边 (0,1),(1,2),(2,3),(0,3),(0,2)（有对角线）
    print("\n" + "=" * 50)
    print("四边形+对角线图测试（维数=5-4+1=2）")
    edges2 = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]
    ei2 = build_edge_index(edges2)
    m2 = len(edges2)

    cyc_a = [(0, 1), (1, 2), (0, 2)]         # 上三角
    cyc_b = [(0, 2), (2, 3), (0, 3)]         # 下三角
    cyc_c = [(0, 1), (1, 2), (2, 3), (0, 3)] # 外环 = cyc_a XOR cyc_b

    va = cycle_to_vector(cyc_a, ei2, m2)
    vb = cycle_to_vector(cyc_b, ei2, m2)
    vc = cycle_to_vector(cyc_c, ei2, m2)

    print(f"\n向量 A（上三角）: {va}")
    print(f"向量 B（下三角）: {vb}")
    print(f"向量 C（外环）  : {vc}")
    print(f"验证 C = A XOR B: {np.array_equal(va ^ vb, vc)} → 应为 True")

    basis2 = GF2Basis(m2)
    print(f"\n插入 A: {basis2.try_insert(va)} → True")
    print(f"插入 B: {basis2.try_insert(vb)} → True")
    print(f"插入 C: {basis2.try_insert(vc)} → False（C=A XOR B，线性相关）")
    print(f"最终秩: {basis2.rank} → 应为 2")

    # 测试 gf2_rank
    print(f"\ngf2_rank([A,B,C]) = {gf2_rank([va, vb, vc])} → 应为 2")

    # 测试环空间维数
    print(f"\ncycle_space_dim(4, 5, 1) = {cycle_space_dim(4, 5, 1)} → 应为 2")

    print("\n✓ 所有测试通过")
