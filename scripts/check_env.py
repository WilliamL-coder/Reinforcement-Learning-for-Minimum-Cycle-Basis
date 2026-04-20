#!/usr/bin/env python3
"""
环境准备与依赖检查脚本
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath('.'))

try:
    import torch
    import numpy as np
    import networkx as nx
    import matplotlib
    import gymnasium
    print("✅ 基础库导入成功")
except ImportError as e:
    print(f"❌ 基础库导入失败: {e}")
    sys.exit(1)

# 检查版本
print("\n=== 库版本检查 ===")
print(f"torch: {torch.__version__}")
print(f"numpy: {np.__version__}")
print(f"networkx: {nx.__version__}")
print(f"matplotlib: {matplotlib.__version__}")
print(f"gymnasium: {gymnasium.__version__}")

# 检查版本要求
print("\n=== 版本要求检查 ===")
torch_version_ok = torch.__version__ >= "1.10"
networkx_version_ok = nx.__version__ >= "2.6"

print(f"torch ≥ 1.10: {'✅' if torch_version_ok else '❌'}")
print(f"networkx ≥ 2.6: {'✅' if networkx_version_ok else '❌'}")

# 尝试导入项目核心模块
print("\n=== 项目模块导入检查 ===")
try:
    from mcb_rl.model.gnn_encoder import GNNCycleEncoder
    from mcb_rl.agent.dqn_agent import DQNAgent
    from mcb_rl.env.mcb_env import MCBEnv
    from mcb_rl.graph.cycle_basis import build_candidate_cycles
    from mcb_rl.graph.graph_generator import generate_er_graph
    print("✅ 项目核心模块导入成功")
except ImportError as e:
    print(f"❌ 项目模块导入失败: {e}")
    sys.exit(1)

# 测试微型图
print("\n=== 功能测试 ===")
try:
    # 创建微型图（5节点）
    G = generate_er_graph(n=5, p=0.5, seed=42)
    print("✅ 微型图生成成功")
    
    # 生成候选环
    cycles, edge_index, edges_list = build_candidate_cycles(G)
    n = G.number_of_nodes()
    m = len(edges_list)
    print(f"✅ 候选环生成成功: {len(cycles)} 个候选环")
    
    # 测试 GCN 编码器
    encoder = GNNCycleEncoder(hidden_dim=32, embed_dim=32)
    
    # 转换为 PyG 数据
    from mcb_rl.model.gnn_encoder import nx_graph_to_pyg
    graph_data = nx_graph_to_pyg(G)
    
    # 创建测试数据
    import torch
    cycle_vectors = torch.randint(0, 2, (len(cycles), m))
    cycle_weights = torch.randn(len(cycles))
    selected_mask = torch.zeros(len(cycles), dtype=torch.float)
    
    # 前向传播
    embeddings = encoder(graph_data, cycle_vectors, cycle_weights, selected_mask)
    print(f"✅ GCN 前向传播成功，输出形状: {embeddings.shape}")
    
    # 测试环境初始化
    env = MCBEnv(G)
    obs, info = env.reset()
    print("✅ 环境初始化成功")
    
    print("\n✅ 环境准备完成，所有模块可用")
    
except Exception as e:
    print(f"❌ 功能测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
