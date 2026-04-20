#!/usr/bin/env python3
"""测试100节点图修复效果"""
import sys
sys.path.insert(0, '.')
import networkx as nx
import torch
import numpy as np
from mcb_rl.model.gnn_encoder import GNNCycleEncoder
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.graph.graph_generator import generate_er_graph

# 生成100节点ER图
print('生成100节点ER图...')
while True:
    G = generate_er_graph(n=100, p=0.08, seed=42)
    if nx.is_connected(G):
        break

print(f'图信息: 节点={G.number_of_nodes()}, 边={G.number_of_edges()}')

# 创建环境
env = MCBEnv(G, max_candidates=2000)
print(f'环空间维数: {env.dim}, 候选环数量: {len(env.cycles)}')

# 加载模型
print('加载模型...')
encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
q_network = QNetwork(embed_dim=64)
target_network = TargetQNetwork(embed_dim=64)
checkpoint = torch.load('checkpoints/checkpoint_episode_1000.pth')
encoder.load_state_dict(checkpoint['encoder'])
q_network.load_state_dict(checkpoint['q_network'])
target_network.load_state_dict(checkpoint['target_network'])
agent = DQNAgent(encoder, q_network, target_network)

# 运行RL
print('运行RL智能体...')
obs, info = env.reset()
done = False
step = 0
while not done and step < 500:
    valid_mask = obs['valid_mask']
    if np.sum(valid_mask) == 0:
        print(f'步骤 {step}: 无有效动作，失败')
        break
    
    action = agent.select_action(obs, epsilon=0.0)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    step += 1
    
    if step % 50 == 0:
        print(f'  步骤 {step}: rank={info["current_rank"]}/{env.dim}')

if done and info.get('terminated'):
    print(f'✅ 成功! 总权重={env.get_current_basis_weight():.2f}, 步数={step}')
else:
    print(f'❌ 失败! 当前rank={info["current_rank"]}/{env.dim}')
