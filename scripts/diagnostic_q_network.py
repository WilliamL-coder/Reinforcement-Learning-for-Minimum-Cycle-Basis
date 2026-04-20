#!/usr/bin/env python3
"""
模型诊断：检查Q网络是否退化
对比模型选择 vs 纯贪心选择
"""
import sys
import os
import torch
import networkx as nx
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from mcb_rl.config import config
from mcb_rl.model.gnn_encoder import GNNCycleEncoder, nx_graph_to_pyg
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.graph.graph_generator import generate_er_graph

def run_diagnostic():
    print("=" * 70)
    print("模型诊断：检查Q网络是否退化为贪心策略")
    print("=" * 70)

    # 创建10节点ER图
    print("\n[1] 生成10节点ER图...")
    G = generate_er_graph(n=10, p=0.3, seed=42)
    while not nx.is_connected(G):
        G = generate_er_graph(n=10, p=0.3, seed=42 + 100)
    print(f"    节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}")

    # 创建PyG数据（与训练一致，使用 nx_graph_to_pyg）
    graph_data = nx_graph_to_pyg(G)

    # 创建环境
    env = MCBEnv(G)
    obs, info = env.reset()
    cycles = env.cycles
    cycle_weights = obs['cycle_weights']
    print(f"    候选环数量: {len(cycles)}")
    print(f"    环权重范围: {min(cycle_weights):.1f} - {max(cycle_weights):.1f}")

    # 加载训练好的模型
    print("\n[2] 加载训练好的模型...")
    try:
        checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')
        encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
        q_network = QNetwork(embed_dim=64)
        encoder.load_state_dict(checkpoint['encoder'])
        q_network.load_state_dict(checkpoint['q_network'])
        print("    ✓ 成功加载模型权重")
    except Exception as e:
        print(f"    ✗ 模型加载失败: {e}")
        return

    # 转换为tensor
    cycle_vectors_tensor = torch.tensor(obs['cycle_vectors'], dtype=torch.float)
    cycle_weights_tensor = torch.tensor(obs['cycle_weights'], dtype=torch.float)
    selected_mask_tensor = torch.tensor(obs['selected_mask'], dtype=torch.float)

    # 获取Q值
    embeddings = encoder(graph_data, cycle_vectors_tensor, cycle_weights_tensor, selected_mask_tensor)
    print(f"    环嵌入维度: {embeddings.shape}")

    q_values = q_network(embeddings).squeeze()
    print(f"    Q值维度: {q_values.shape}")

    print("\n[3] Q网络输出的Q值分布:")
    q_np = q_values.detach().numpy()
    print(f"    最大值: {q_np.max():.4f}")
    print(f"    最小值: {q_np.min():.4f}")
    print(f"    均值: {q_np.mean():.4f}")
    print(f"    标准差: {q_np.std():.4f}")
    if q_np.std() < 0.01:
        print("    ⚠️ 警告: 标准差接近0，Q网络输出几乎相同，模型可能未收敛!")

    # 只看valid的Q值
    valid_mask = obs['valid_mask']
    valid_q = q_np[valid_mask]
    print(f"\n[4] Valid动作的Q值分布 ({sum(valid_mask)}个):")
    print(f"    最大值: {valid_q.max():.4f}")
    print(f"    最小值: {valid_q.min():.4f}")
    if len(valid_q) > 1:
        print(f"    标准差: {valid_q.std():.4f}")

    # 显示所有候选环的Q值
    print("\n[5] 所有候选环的Q值详情:")
    print(f"    {'环索引':<10} {'Q值':<12} {'权重':<10} {'是否valid':<10}")
    print("    " + "-" * 45)
    for i in range(len(cycles)):
        marker = "←最高Q" if i == np.argmax(q_np) else ""
        print(f"    {i:<10} {q_np[i]:<12.4f} {cycle_weights[i]:<10.1f} {str(valid_mask[i]):<10} {marker}")

    # 策略1: 模型选择
    print("\n[6] 策略1: 模型选择 (epsilon=0)")
    model_choices = []
    env1 = MCBEnv(G)
    obs1, info1 = env1.reset()
    done1 = False
    step = 0

    while not done1:
        # 转换为tensor
        cv = torch.tensor(obs1['cycle_vectors'], dtype=torch.float)
        cw = torch.tensor(obs1['cycle_weights'], dtype=torch.float)
        sm = torch.tensor(obs1['selected_mask'], dtype=torch.float)
        gd = nx_graph_to_pyg(G)

        # 获取Q值
        q_vals = q_network(encoder(gd, cv, cw, sm)).squeeze().detach().numpy()

        # 选择Q值最大的valid动作
        valid_m = obs1['valid_mask']
        q_vals_invalid = q_vals.copy()
        q_vals_invalid[~valid_m] = -np.inf
        action = int(np.argmax(q_vals_invalid))

        print(f"    Step {step}: 选择环{action}, Q值={q_vals[action]:.4f}, 权重={obs1['cycle_weights'][action]:.1f}")
        model_choices.append(action)

        obs1, reward1, terminated1, truncated1, info1 = env1.step(action)
        done1 = terminated1 or truncated1
        step += 1

    print(f"    模型选择序列: {model_choices}")

    # 策略2: 纯贪心选择
    print("\n[7] 策略2: 纯贪心选择 (权重最小的valid环)")
    greedy_choices = []
    env2 = MCBEnv(G)
    obs2, info2 = env2.reset()
    done2 = False
    step = 0

    while not done2:
        valid_m = obs2['valid_mask']
        weights = obs2['cycle_weights']

        # 选择权重最小的valid环
        valid_weights = weights.copy()
        valid_weights[~valid_m] = np.inf
        action = int(np.argmin(valid_weights))

        print(f"    Step {step}: 选择环{action}, 权重={weights[action]:.1f}, Q值={q_np[action]:.4f}")
        greedy_choices.append(action)

        obs2, reward2, terminated2, truncated2, info2 = env2.step(action)
        done2 = terminated2 or truncated2
        step += 1

    print(f"    贪心选择序列: {greedy_choices}")

    # 对比结果
    print("\n[8] 选择序列对比:")
    print(f"    模型选择:   {model_choices}")
    print(f"    贪心选择:   {greedy_choices}")

    if model_choices == greedy_choices:
        print("    ⚠️ 警告: 两者选择完全一致! Q网络可能退化为贪心策略!")
    else:
        diff_count = sum(1 for a, b in zip(model_choices, greedy_choices) if a != b)
        print(f"    ✓ 存在差异: {diff_count}/{len(model_choices)} 步不同")

        # 检查差异位置
        print("    差异详情:")
        for i, (a, b) in enumerate(zip(model_choices, greedy_choices)):
            if a != b:
                print(f"      Step {i}: 模型选{a}(Q={q_np[a]:.4f}), 贪心选{b}(Q={q_np[b]:.4f})")

    # 最终权重对比
    print("\n[9] 最终结果对比:")
    print(f"    模型最终权重: {env1.get_current_basis_weight():.1f}")
    print(f"    贪心最终权重: {env2.get_current_basis_weight():.1f}")

    try:
        exact_cycles = nx.minimum_cycle_basis(G, weight='weight')
        exact_weight = sum(
            sum(G[u][v]['weight'] for u, v in zip(cycle, cycle[1:] + [cycle[0]]))
            for cycle in exact_cycles
        )
        print(f"    精确最优权重: {exact_weight:.1f}")
        print(f"    模型近似比: {env1.get_current_basis_weight()/exact_weight:.3f}")
        print(f"    贪心近似比: {env2.get_current_basis_weight()/exact_weight:.3f}")
    except Exception as e:
        print(f"    精确解计算失败: {e}")

    print("\n" + "=" * 70)
    print("诊断完成")
    print("=" * 70)

if __name__ == "__main__":
    run_diagnostic()