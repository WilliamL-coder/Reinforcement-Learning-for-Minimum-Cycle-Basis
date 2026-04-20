#!/usr/bin/env python3
"""
重新训练模型，每 50 个 episode 监控 Q 值标准差、loss、近似比。
边权来自 graph_generator 默认 [1.0, 5.0]。
"""
import sys
import os
import copy
import torch
import numpy as np
import networkx as nx
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from mcb_rl.model.gnn_encoder import GNNCycleEncoder, nx_graph_to_pyg
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.train.trainer import Trainer
from mcb_rl.train.curriculum import CurriculumScheduler
from mcb_rl.config import config
from mcb_rl.graph.graph_generator import generate_er_graph, generate_ba_graph
from mcb_rl.eval.evaluator import Evaluator


def compute_q_std(agent, G):
    """对固定图在初始观测下，对 valid 动作的 Q 值求标准差（使用 obs 中的 selected_mask）。"""
    env = MCBEnv(G)
    obs, _ = env.reset()
    obs["graph"] = G

    graph_data = nx_graph_to_pyg(G)
    cycle_vectors = torch.tensor(obs["cycle_vectors"], dtype=torch.float)
    cycle_weights = torch.tensor(obs["cycle_weights"], dtype=torch.float)
    selected_mask = torch.tensor(obs["selected_mask"], dtype=torch.float)

    agent.encoder.eval()
    agent.q_network.eval()
    with torch.no_grad():
        embeddings = agent.encoder(
            graph_data, cycle_vectors, cycle_weights, selected_mask
        )
        q_values = agent.q_network(embeddings).squeeze().detach().numpy()

    valid_mask = obs["valid_mask"]
    valid_q = q_values[valid_mask]

    if len(valid_q) > 1:
        return float(valid_q.std())
    return 0.0


def compute_q_std_zero_mask_untrained(graphs_unweighted):
    """修复前基线：随机初始化网络，selected_mask 全 0，边权=1。"""
    torch.manual_seed(0)
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_net = QNetwork(embed_dim=64)
    encoder.eval()
    q_net.eval()
    stds = []
    for G in graphs_unweighted:
        env = MCBEnv(G)
        obs, _ = env.reset()
        obs["graph"] = G
        graph_data = nx_graph_to_pyg(G)
        cv = torch.tensor(obs["cycle_vectors"], dtype=torch.float)
        cw = torch.tensor(obs["cycle_weights"], dtype=torch.float)
        sm = torch.zeros(env.num_candidates, dtype=torch.float)
        with torch.no_grad():
            emb = encoder(graph_data, cv, cw, sm)
            q_values = q_net(emb).squeeze().numpy()
        vm = obs["valid_mask"]
        vq = q_values[vm]
        stds.append(float(vq.std()) if len(vq) > 1 else 0.0)
    return float(np.mean(stds))


def build_fixed_test_graphs():
    """与 Trainer._generate_eval_graphs 一致的 5 张固定结构图（随机边权 [1,5]）。"""
    graphs = []
    for i in range(5):
        if i < 3:
            n = 10 + i * 2
            p = 0.4
            G = generate_er_graph(n, p, config.SEED + i * 100)
        else:
            n = 12 + (i - 3) * 2
            G = generate_ba_graph(n, 2, config.SEED + i * 100)
        graphs.append(G)
    return graphs


def to_unweighted_graphs(graphs):
    """同拓扑，边权全部设为 1.0（修复前评估）。"""
    out = []
    for G in graphs:
        H = copy.deepcopy(G)
        for u, v in H.edges():
            H[u][v]["weight"] = 1.0
        out.append(H)
    return out


def mean_q_std_on_graphs(agent, graphs):
    return float(np.mean([compute_q_std(agent, G) for G in graphs]))


def print_comparison_table(agent_trained, test_graphs_weighted, test_graphs_unweighted):
    """修复前：边权=1、无状态（全零 selected_mask）+ 未训练网络用于 Q_std；近似比/成功率用未训练 agent。"""
    ev_untrained = Evaluator(
        DQNAgent(
            GNNCycleEncoder(hidden_dim=64, embed_dim=64),
            QNetwork(embed_dim=64),
            TargetQNetwork(embed_dim=64),
        )
    )
    res_before = ev_untrained.evaluate_dataset(test_graphs_unweighted)
    q_std_before = compute_q_std_zero_mask_untrained(test_graphs_unweighted)

    ev_after = Evaluator(agent_trained)
    res_after = ev_after.evaluate_dataset(test_graphs_weighted)
    q_std_after = mean_q_std_on_graphs(agent_trained, test_graphs_weighted)

    print("")
    print("=" * 60)
    print("5 个固定测试图：修复前 vs 修复后")
    print("=" * 60)
    print(f"{'':12} | {'修复前':^10} | {'修复后':^10}")
    print("-" * 40)
    print(
        f"{'近似比均值':12} | {res_before.avg_approx_ratio:10.3f} | {res_after.avg_approx_ratio:10.3f}"
    )
    print(f"{'Q值std':12} | {q_std_before:10.4f} | {q_std_after:10.4f}")
    print(
        f"{'成功率':12} | {res_before.success_rate * 100:9.0f}% | {res_after.success_rate * 100:9.0f}%"
    )
    print("=" * 60)


def train_with_monitoring():
    print("=" * 70)
    print("训练 200 episodes（课程图，边权 [1.0, 5.0]），每 50 ep 打印监控")
    print("=" * 70)

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    curriculum = CurriculumScheduler(seed=42)
    agent = DQNAgent(encoder, q_network, target_network)
    trainer = Trainer(agent, curriculum)

    total_episodes = 200
    monitor_interval = 50

    monitor_graph = generate_er_graph(10, 0.3, seed=42)
    print(
        f"监控图(seed=42): {monitor_graph.number_of_nodes()} 节点, "
        f"{monitor_graph.number_of_edges()} 边"
    )

    test_graphs = build_fixed_test_graphs()
    test_graphs_uw = to_unweighted_graphs(test_graphs)

    for episode in range(total_episodes):
        if trainer.curriculum is not None:
            G = trainer.curriculum.get_graph(episode)
        else:
            G = generate_er_graph(25, 0.16, seed=42 + episode)
            while not nx.is_connected(G):
                G = generate_er_graph(25, 0.16, seed=42 + episode + 100)

        env = MCBEnv(G)
        obs, _ = env.reset()
        obs["graph"] = G

        epsilon = trainer._epsilon_schedule(episode)

        episode_loss = []
        done = False

        while not done:
            action = agent.select_action(obs, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs["graph"] = G
            agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
            if len(agent.buffer) >= config.dqn.batch_size:
                loss = agent.learn()
                episode_loss.append(loss)
            obs = next_obs
            done = terminated or truncated

        avg_loss = np.mean(episode_loss) if episode_loss else 0.0

        if (episode + 1) % monitor_interval == 0:
            q_std = compute_q_std(agent, monitor_graph)
            approx_ratio, success_rate, _ = trainer._evaluate(episode)
            print(
                f"Episode {episode + 1}/{total_episodes}, "
                f"平均Loss: {avg_loss:.4f}, "
                f"Q值标准差(监控图): {q_std:.6f}, "
                f"近似比(验证集): {approx_ratio:.3f}, "
                f"成功率: {success_rate:.2f}"
            )

    print("\n" + "=" * 70)
    print("训练完成，保存模型并做 5 图对比评估")
    print("=" * 70)

    save_path = os.path.join(
        config.path.checkpoints_dir,
        f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth",
    )
    os.makedirs(config.path.checkpoints_dir, exist_ok=True)
    agent.save(save_path)
    print(f"模型已保存: {save_path}")

    best_symlink = os.path.join(config.path.checkpoints_dir, "best_model.pth")
    try:
        if os.path.exists(best_symlink):
            os.remove(best_symlink)
        os.symlink(os.path.abspath(save_path), best_symlink)
    except OSError:
        pass

    print_comparison_table(agent, test_graphs, test_graphs_uw)

    return agent


if __name__ == "__main__":
    train_with_monitoring()
