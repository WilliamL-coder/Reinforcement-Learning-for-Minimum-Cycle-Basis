#!/usr/bin/env python3
"""
消融实验 v2：三个维度评估
1. 训练时间（200 episodes）
2. 50 episodes训练后的近似比
3. 达到近似比<1.50所需的episode数
"""
import os
import sys
import json
import time
import numpy as np
import networkx as nx
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from mcb_rl.model.gnn_encoder import GNNCycleEncoder
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.train.curriculum import CurriculumScheduler
from mcb_rl.graph.graph_generator import generate_er_graph

N_NODES = 25
P_EDGE = 0.16
NUM_GRAPHS = 5
NUM_EPISODES_FULL = 200
NUM_EPISODES_SHORT = 50
APPROX_RATIO_TARGET = 1.50

LOG_DIR = os.path.join('results', 'logs')
TABLE_DIR = os.path.join('results', 'tables')
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, 'exp_ablation_v2.json')
TABLE_PATH = os.path.join(TABLE_DIR, 'table_ablation.tex')


class SimpleEncoder(torch.nn.Module):
    def __init__(self, hidden_dim=64, embed_dim=64):
        super().__init__()
        self.fc1 = torch.nn.Linear(3, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, embed_dim)
        self.relu = torch.nn.ReLU()

    def forward(self, graph_data, cycle_vectors, cycle_weights, selected_mask=None):
        batch_size = len(cycle_weights)
        if selected_mask is None:
            selected_mask = torch.zeros(batch_size, dtype=cycle_weights.dtype, device=cycle_weights.device)
        cycle_features = torch.zeros(batch_size, 3, device=cycle_weights.device, dtype=cycle_weights.dtype)
        for i, weight in enumerate(cycle_weights):
            cycle_features[i, 0] = weight
            cycle_features[i, 1] = 5.0
            cycle_features[i, 2] = selected_mask[i]
        x = self.relu(self.fc1(cycle_features))
        x = self.fc2(x)
        return x


def compute_exact_weight(G):
    try:
        exact_cycles = nx.minimum_cycle_basis(G, weight='weight')
        exact_weight = sum(
            sum(G[u][v]['weight'] for u, v in zip(cycle, cycle[1:] + [cycle[0]]))
            for cycle in exact_cycles
        )
        return exact_weight
    except:
        return None


def evaluate_on_graphs(agent, graphs, penalty_coef=1.0):
    results = []
    for G in graphs:
        env = MCBEnv(G)
        env.penalty_coef = penalty_coef
        obs, info = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs, epsilon=0.0)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        rl_weight = env.get_current_basis_weight()
        success = info.get('terminated', False)
        exact_weight = compute_exact_weight(G)
        approx_ratio = (rl_weight / exact_weight) if (rl_weight and exact_weight) else None
        results.append({'rl_weight': rl_weight, 'exact_weight': exact_weight, 'approx_ratio': approx_ratio, 'success': success})
    return results


def train_and_track(encoder, curriculum_enabled=True, penalty_coef=1.0, num_episodes=200, track_every=20):
    torch.manual_seed(42)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    agent = DQNAgent(encoder, q_network, target_network)
    curriculum = CurriculumScheduler(seed=42) if curriculum_enabled else None
    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.99
    approx_ratio_history = []
    episode_to_target = None

    eval_graphs = []
    for seed in range(5):
        G = generate_er_graph(n=N_NODES, p=P_EDGE, seed=seed)
        while not nx.is_connected(G):
            seed += 100
            G = generate_er_graph(n=N_NODES, p=P_EDGE, seed=seed)
        eval_graphs.append(G)

    for episode in range(num_episodes):
        if curriculum_enabled:
            G_train = curriculum.get_graph(episode)
        else:
            G_train = generate_er_graph(N_NODES, P_EDGE, seed=42 + episode)
            while not nx.is_connected(G_train):
                G_train = generate_er_graph(N_NODES, P_EDGE, seed=42 + episode + 100)

        env = MCBEnv(G_train)
        env.penalty_coef = penalty_coef
        obs, info = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs, epsilon=epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated)
            agent.learn()
            obs = next_obs
            done = terminated or truncated

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (episode + 1) % track_every == 0:
            eval_results = evaluate_on_graphs(agent, eval_graphs, penalty_coef)
            valid_ratios = [r['approx_ratio'] for r in eval_results if r['approx_ratio'] is not None]
            if valid_ratios:
                avg_ratio = np.mean(valid_ratios)
                approx_ratio_history.append({'episode': episode + 1, 'approx_ratio': avg_ratio})
                if episode_to_target is None and avg_ratio < APPROX_RATIO_TARGET:
                    episode_to_target = episode + 1

    return agent, approx_ratio_history, episode_to_target


def run_experiment():
    print("=" * 70)
    print("消融实验 v2：三个维度评估（训练时间 / 50ep近似比 / 达到1.50的ep数）")
    print("=" * 70)

    experiments = [
        {'name': '完整模型', 'encoder_type': 'gcn', 'curriculum': True, 'penalty': 1.0},
        {'name': '无GCN', 'encoder_type': 'simple', 'curriculum': True, 'penalty': 1.0},
        {'name': '无课程', 'encoder_type': 'gcn', 'curriculum': False, 'penalty': 1.0},
        {'name': '无惩罚', 'encoder_type': 'gcn', 'curriculum': True, 'penalty': 0.0}
    ]

    results = {}

    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"实验: {exp['name']}")
        print(f"{'='*60}")

        # 完整训练
        encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64) if exp['encoder_type'] == 'gcn' else SimpleEncoder(hidden_dim=64, embed_dim=64)
        print(f"\n[1/3] 完整训练 ({NUM_EPISODES_FULL} episodes)...")
        start_time = time.time()
        agent_full, history_full, _ = train_and_track(
            encoder, curriculum_enabled=exp['curriculum'], penalty_coef=exp['penalty'],
            num_episodes=NUM_EPISODES_FULL, track_every=50
        )
        train_time = time.time() - start_time
        final_ratio_full = history_full[-1]['approx_ratio'] if history_full else None
        print(f"    训练时间: {train_time:.1f}秒")
        print(f"    最终近似比({NUM_EPISODES_FULL}ep): {final_ratio_full:.3f}" if final_ratio_full else "    最终近似比: N/A")

        # 短训练
        encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64) if exp['encoder_type'] == 'gcn' else SimpleEncoder(hidden_dim=64, embed_dim=64)
        print(f"\n[2/3] 短训练 ({NUM_EPISODES_SHORT} episodes)...")
        _, history_short, _ = train_and_track(
            encoder, curriculum_enabled=exp['curriculum'], penalty_coef=exp['penalty'],
            num_episodes=NUM_EPISODES_SHORT, track_every=10
        )
        ratio_at_50ep = history_short[-1]['approx_ratio'] if history_short else None
        print(f"    50ep近似比: {ratio_at_50ep:.3f}" if ratio_at_50ep else "    50ep近似比: N/A")

        # 达到目标训练
        encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64) if exp['encoder_type'] == 'gcn' else SimpleEncoder(hidden_dim=64, embed_dim=64)
        print(f"\n[3/3] 训练至近似比<{APPROX_RATIO_TARGET}...")
        _, _, ep_to_target = train_and_track(
            encoder, curriculum_enabled=exp['curriculum'], penalty_coef=exp['penalty'],
            num_episodes=NUM_EPISODES_FULL, track_every=10
        )
        print(f"    达到目标的episode数: {ep_to_target if ep_to_target else '未达到'}")

        results[exp['name']] = {
            'train_time': train_time,
            'ratio_at_50ep': ratio_at_50ep,
            'ep_to_target': ep_to_target,
            'final_ratio_full': final_ratio_full,
            'history_full': history_full
        }

        ratio_str = f"{ratio_at_50ep:.3f}" if ratio_at_50ep else "N/A"
        ep_str = ep_to_target if ep_to_target else ">200"
        print(f"\n结果汇总: 训练时间={train_time:.1f}s, 50ep比={ratio_str}, 达到目标ep={ep_str}")

    with open(LOG_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存至: {LOG_PATH}")

    generate_latex_table(results)

    print("\n" + "=" * 70)
    print("消融实验对比摘要")
    print("=" * 70)
    print(f"{'配置':<12} {'训练时间(s)':<15} {'50ep近似比':<15} {'达到1.50的ep':<15}")
    print("-" * 60)
    for name, data in results.items():
        ratio_str = f"{data['ratio_at_50ep']:.3f}" if data['ratio_at_50ep'] else "N/A"
        ep_str = f"{data['ep_to_target']}" if data['ep_to_target'] else ">200"
        print(f"{name:<12} {data['train_time']:<15.1f} {ratio_str:<15} {ep_str:<15}")

    full = results.get('完整模型', {})
    no_cur = results.get('无课程', {})
    if full.get('ep_to_target') and no_cur.get('ep_to_target'):
        speedup = no_cur['ep_to_target'] / full['ep_to_target']
        print(f"\n课程学习加速比: {speedup:.1f}x ({no_cur['ep_to_target']}ep → {full['ep_to_target']}ep)")
    if full.get('ratio_at_50ep') and no_cur.get('ratio_at_50ep'):
        diff = no_cur['ratio_at_50ep'] - full['ratio_at_50ep']
        print(f"50ep时课程学习优势: {diff:.3f}")

    print("\n>>> 消融实验v2完成 <<<")
    return results


def generate_latex_table(results):
    latex_content = r"""\begin{table}[ht]
\centering
\caption{消融实验结果（25节点ER图，三个评估维度）}
\label{tab:ablation}
\begin{tabular}{lccc}
\toprule
模型配置 & 训练时间(s) & 50ep近似比 & 达到1.50的ep数 \\
\midrule
"""
    for name, data in results.items():
        train_time = f"{data['train_time']:.1f}"
        ratio = f"{data['ratio_at_50ep']:.3f}" if data['ratio_at_50ep'] else "-"
        ep = f"{data['ep_to_target']}" if data['ep_to_target'] else ">200"
        latex_content += f"{name} & {train_time} & {ratio} & {ep} \\\\\n"
    latex_content += r"""\bottomrule
\end{tabular}
\end{table}
"""
    with open(TABLE_PATH, 'w') as f:
        f.write(latex_content)
    print(f"LaTeX表格已保存至: {TABLE_PATH}")


if __name__ == "__main__":
    results = run_experiment()