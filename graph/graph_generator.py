import os
import random
import pickle
import networkx as nx
from typing import Tuple, List
from mcb_rl.config import config


def generate_er_graph(n: int, p: float, seed: int = None, weight_range: Tuple[float, float] = (1.0, 5.0)) -> nx.Graph:
    """
    生成 Erdős-Rényi 图
    
    Args:
        n: 节点数
        p: 连接概率
        seed: 随机种子
        weight_range: 边权重范围
    
    Returns:
        连通的 ER 图，边带有"weight"属性
    """
    # 生成 ER 图
    G = nx.erdos_renyi_graph(n, p, seed=seed)
    
    # 确保图连通
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(n, p, seed=seed)
        if seed is not None:
            seed += 1
    
    # 添加边权重
    for u, v in G.edges():
        G[u][v]['weight'] = random.uniform(weight_range[0], weight_range[1])
    
    return G


def generate_ba_graph(n: int, m_edges: int, seed: int = None, weight_range: Tuple[float, float] = (1.0, 5.0)) -> nx.Graph:
    """
    生成 Barabási-Albert 图
    
    Args:
        n: 节点数
        m_edges: 每个新节点添加的边数
        seed: 随机种子
        weight_range: 边权重范围
    
    Returns:
        连通的 BA 图，边带有"weight"属性
    """
    # 生成 BA 图
    G = nx.barabasi_albert_graph(n, m_edges, seed=seed)
    
    # BA 图默认是连通的，这里添加边权重
    for u, v in G.edges():
        G[u][v]['weight'] = random.uniform(weight_range[0], weight_range[1])
    
    return G


def generate_grid_graph(rows: int, cols: int, weight_range: Tuple[float, float] = (1.0, 5.0)) -> nx.Graph:
    """
    生成网格图
    
    Args:
        rows: 行数
        cols: 列数
        weight_range: 边权重范围
    
    Returns:
        连通的网格图，边带有"weight"属性
    """
    # 生成网格图
    G = nx.grid_2d_graph(rows, cols)
    
    # 转换节点标签为整数
    G = nx.convert_node_labels_to_integers(G)
    
    # 添加边权重
    for u, v in G.edges():
        G[u][v]['weight'] = random.uniform(weight_range[0], weight_range[1])
    
    return G


def generate_dataset(
    graph_type: str,
    num_graphs: int,
    n_range: Tuple[int, int] = None,
    rows_range: Tuple[int, int] = None,
    cols_range: Tuple[int, int] = None,
    seed: int = None,
    weight_range: Tuple[float, float] = (1.0, 5.0)
) -> List[str]:
    """
    批量生成图数据集
    
    Args:
        graph_type: 图类型，可选 'er', 'ba', 'grid'
        num_graphs: 生成的图数量
        n_range: 节点数范围（用于 er 和 ba 图）
        rows_range: 行数范围（用于 grid 图）
        cols_range: 列数范围（用于 grid 图）
        seed: 随机种子
        weight_range: 边权重范围
    
    Returns:
        生成的图文件路径列表
    """
    # 确保数据目录存在
    data_dir = os.path.join(config.path.data_dir)
    os.makedirs(data_dir, exist_ok=True)
    
    file_paths = []
    random.seed(seed)
    
    for i in range(num_graphs):
        if graph_type == 'er':
            if n_range is None:
                n_range = config.graph_generator.er_n_range
            n = random.randint(n_range[0], n_range[1])
            p = config.graph_generator.er_p
            G = generate_er_graph(n, p, seed=seed, weight_range=weight_range)
            filename = f"er_graph_{n}_{i}.gpickle"
        
        elif graph_type == 'ba':
            if n_range is None:
                n_range = config.graph_generator.ba_n_range
            n = random.randint(n_range[0], n_range[1])
            m_edges = config.graph_generator.ba_m_edges
            G = generate_ba_graph(n, m_edges, seed=seed, weight_range=weight_range)
            filename = f"ba_graph_{n}_{i}.gpickle"
        
        elif graph_type == 'grid':
            if rows_range is None:
                rows_range = config.graph_generator.grid_rows_range
            if cols_range is None:
                cols_range = config.graph_generator.grid_cols_range
            rows = random.randint(rows_range[0], rows_range[1])
            cols = random.randint(cols_range[0], cols_range[1])
            G = generate_grid_graph(rows, cols, weight_range=weight_range)
            filename = f"grid_graph_{rows}x{cols}_{i}.gpickle"
        
        else:
            raise ValueError(f"Unknown graph type: {graph_type}")
        
        # 保存图
        file_path = os.path.join(data_dir, filename)
        with open(file_path, 'wb') as f:
            pickle.dump(G, f)
        file_paths.append(file_path)
        
        if seed is not None:
            seed += 1
    
    return file_paths


if __name__ == "__main__":
    """单元测试"""
    print("=== 开始 Task 0 图生成测试 ===")
    
    # 测试 1: 生成 ER 图
    print("\n1. 测试 ER 图生成:")
    er_graph = generate_er_graph(10, 0.3, seed=42, weight_range=(1.0, 5.0))
    assert nx.is_connected(er_graph), "ER 图不连通"
    assert all('weight' in er_graph[u][v] for u, v in er_graph.edges()), "ER 图缺少权重属性"
    assert all(1.0 <= er_graph[u][v]['weight'] <= 5.0 for u, v in er_graph.edges()), "ER 图权重不在范围内"
    print(f"   ✓ ER 图生成成功: {er_graph.number_of_nodes()} 节点, {er_graph.number_of_edges()} 边")
    
    # 测试 2: 生成 BA 图
    print("\n2. 测试 BA 图生成:")
    ba_graph = generate_ba_graph(10, 2, seed=42, weight_range=(1.0, 5.0))
    assert nx.is_connected(ba_graph), "BA 图不连通"
    assert all('weight' in ba_graph[u][v] for u, v in ba_graph.edges()), "BA 图缺少权重属性"
    assert all(1.0 <= ba_graph[u][v]['weight'] <= 5.0 for u, v in ba_graph.edges()), "BA 图权重不在范围内"
    print(f"   ✓ BA 图生成成功: {ba_graph.number_of_nodes()} 节点, {ba_graph.number_of_edges()} 边")
    
    # 测试 3: 生成网格图
    print("\n3. 测试网格图生成:")
    grid_graph = generate_grid_graph(3, 3, weight_range=(1.0, 5.0))
    assert nx.is_connected(grid_graph), "网格图不连通"
    assert all('weight' in grid_graph[u][v] for u, v in grid_graph.edges()), "网格图缺少权重属性"
    assert all(1.0 <= grid_graph[u][v]['weight'] <= 5.0 for u, v in grid_graph.edges()), "网格图权重不在范围内"
    print(f"   ✓ 网格图生成成功: {grid_graph.number_of_nodes()} 节点, {grid_graph.number_of_edges()} 边")
    
    # 测试 4: 批量生成
    print("\n4. 测试批量生成:")
    er_files = generate_dataset('er', 2, n_range=(5, 10), seed=42)
    assert len(er_files) == 2, "ER 图批量生成失败"
    print(f"   ✓ ER 图批量生成成功: {len(er_files)} 个文件")
    
    ba_files = generate_dataset('ba', 2, n_range=(5, 10), seed=42)
    assert len(ba_files) == 2, "BA 图批量生成失败"
    print(f"   ✓ BA 图批量生成成功: {len(ba_files)} 个文件")
    
    grid_files = generate_dataset('grid', 2, rows_range=(2, 4), cols_range=(2, 4), seed=42)
    assert len(grid_files) == 2, "网格图批量生成失败"
    print(f"   ✓ 网格图批量生成成功: {len(grid_files)} 个文件")
    
    # 测试 5: 计算环空间维数并打印统计信息
    print("\n5. 图统计信息:")
    
    def compute_cycle_space_dimension(G):
        """计算环空间维数"""
        return G.number_of_edges() - G.number_of_nodes() + 1
    
    print("   ER 图:")
    print(f"   - 节点数: {er_graph.number_of_nodes()}")
    print(f"   - 边数: {er_graph.number_of_edges()}")
    print(f"   - 环空间维数: {compute_cycle_space_dimension(er_graph)}")
    
    print("   BA 图:")
    print(f"   - 节点数: {ba_graph.number_of_nodes()}")
    print(f"   - 边数: {ba_graph.number_of_edges()}")
    print(f"   - 环空间维数: {compute_cycle_space_dimension(ba_graph)}")
    
    print("   网格图:")
    print(f"   - 节点数: {grid_graph.number_of_nodes()}")
    print(f"   - 边数: {grid_graph.number_of_edges()}")
    print(f"   - 环空间维数: {compute_cycle_space_dimension(grid_graph)}")
    
    print("\n=== Task 0 所有测试通过，请用户确认后继续 Task 1 ===")
