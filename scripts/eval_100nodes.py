#!/usr/bin/env python3
"""
100 节点 ER 随机图的性能评估脚本

特别注意：100 节点图的候选环数量可能较多，请注意内存占用。
如果 RL 推理时间过长，脚本会自动减少评估图的数量。
"""
import sys
import os
import json
import time
import numpy as np
import networkx as nx
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath('.'))

try:
    from mcb_rl.model.gnn_encoder import GNNCycleEncoder
    from mcb_rl.model.q_network import QNetwork, TargetQNetwork
    from mcb_rl.agent.dqn_agent import DQNAgent
    from mcb_rl.env.mcb_env import MCBEnv
    from mcb_rl.graph.cycle_basis import build_candidate_cycles, greedy_mcb
    from mcb_rl.graph.gf2_utils import GF2Basis, cycle_space_dim
    from mcb_rl.graph.graph_generator import generate_er_graph
    print("✅ 项目模块导入成功")
except ImportError as e:
    print(f"❌ 项目模块导入失败: {e}")
    sys.exit(1)

# 配置参数
N_NODES = 100
P_EDGE = 0.08  # 保持稀疏以保证运行速度
MAX_GRAPHS = 5  # 减少评估图数，避免超时
MIN_GRAPHS = 3   # 最小评估图数
MODEL_PATH = "checkpoints/checkpoint_episode_1000.pth"
RESULTS_PATH = "results_100nodes.json"
MAX_INFERENCE_TIME = 30  # 减少最大推理时间，避免超时

# 性能优化参数
MAX_CANDIDATES = 2000  # 增加候选环数量，确保有足够的线性无关环


def is_connected(graph):
    """检查图是否连通"""
    return nx.is_connected(graph)


def get_exact_mcb_weight(graph):
    """使用 NetworkX 的最小环基算法获取精确解的总权重"""
    try:
        # 检查 NetworkX 版本和函数行为
        import networkx as nx
        
        # 尝试使用不同的方法获取最小环基
        if hasattr(nx, 'minimum_cycle_basis'):
            # 对于 NetworkX 3.0+，minimum_cycle_basis 返回环列表
            cycles = nx.minimum_cycle_basis(graph)
            total_weight = sum(
                sum(graph[u][v].get("weight", 1.0) for u, v in zip(cycle, cycle[1:]))
                for cycle in cycles
            )
            return total_weight
        else:
            # 对于旧版本，使用其他方法
            print("❌ 不支持的 NetworkX 版本")
            return None
    except Exception as e:
        print(f"❌ 精确算法失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_rl_agent(env, agent, epsilon=0.0):
    """运行 RL 智能体求解"""
    obs, info = env.reset()
    done = False
    start_time = time.time()
    
    while not done:
        # 检查超时
        if time.time() - start_time > MAX_INFERENCE_TIME:
            print("  ⚠️ RL 推理超时")
            return None, MAX_INFERENCE_TIME
        
        # 检查是否有有效动作
        valid_mask = obs["valid_mask"]
        if np.sum(valid_mask) == 0:
            print("  ⚠️ 无有效动作可用")
            return None, time.time() - start_time
        
        try:
            action = agent.select_action(obs, epsilon)
        except ValueError:
            print("  ⚠️ 智能体选择动作失败")
            return None, time.time() - start_time
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    
    inference_time = time.time() - start_time
    rl_weight = env.get_current_basis_weight()
    
    # 验证线性无关性
    basis = GF2Basis(env.m)
    for idx in env.selected_indices:
        cycle = env.cycles[idx]
        if not basis.try_insert(cycle.vector):
            return None, inference_time  # 线性相关
    
    return rl_weight, inference_time


def evaluate_graph(graph, agent):
    """评估单个图"""
    # 获取精确解
    exact_weight = get_exact_mcb_weight(graph)
    if exact_weight is None:
        return None
    
    # 运行 RL 智能体，限制候选环数量以减少内存占用和推理时间
    env = MCBEnv(graph, max_candidates=MAX_CANDIDATES)
    print(f"  候选环数量: {env.num_candidates}")
    rl_weight, inference_time = run_rl_agent(env, agent)
    
    if rl_weight is None:
        success = False
        approx_ratio = None
    else:
        success = True
        approx_ratio = rl_weight / exact_weight
    
    return {
        "exact_weight": exact_weight,
        "rl_weight": rl_weight,
        "approx_ratio": approx_ratio,
        "success": success,
        "inference_time": inference_time,
        "num_nodes": N_NODES,
        "num_edges": graph.number_of_edges()
    }


def main():
    print("=" * 60)
    print("100 节点 ER 随机图性能评估")
    print("=" * 60)
    print(f"配置: 节点数={N_NODES}, 边概率={P_EDGE}, 最大图数={MAX_GRAPHS}")
    print(f"超时设置: {MAX_INFERENCE_TIME}秒")
    
    # 检查模型文件
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件不存在: {MODEL_PATH}")
        print("请先训练模型或放置模型文件到指定路径")
        sys.exit(1)
    
    # 加载模型
    print("\n加载模型...")
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    
    try:
        checkpoint = torch.load(MODEL_PATH)
        encoder.load_state_dict(checkpoint["encoder"])
        q_network.load_state_dict(checkpoint["q_network"])
        target_network.load_state_dict(checkpoint["target_network"])
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        sys.exit(1)
    
    agent = DQNAgent(encoder, q_network, target_network)
    
    # 生成并评估图
    results = []
    success_count = 0
    
    for i in range(MAX_GRAPHS):
        print(f"\n生成并评估图 {i+1}/{MAX_GRAPHS}...")
        
        # 生成连通图
        while True:
            graph = generate_er_graph(n=N_NODES, p=P_EDGE, seed=i+42)
            if is_connected(graph):
                break
        print(f"  图 {i+1}: 节点={N_NODES}, 边={graph.number_of_edges()}, 连通={is_connected(graph)}")
        
        # 评估
        result = evaluate_graph(graph, agent)
        if result:
            results.append(result)
            if result['success']:
                success_count += 1
                print(f"  精确解权重: {result['exact_weight']:.2f}")
                print(f"  RL 解权重: {result['rl_weight']:.2f}")
                print(f"  近似比: {result['approx_ratio']:.3f}")
                print(f"  推理时间: {result['inference_time']:.4f}s")
            else:
                print(f"  RL 求解失败: 线性相关或超时")
        else:
            print(f"  评估失败")
        
        # 如果达到最小图数且连续失败，提前结束
        if i >= MIN_GRAPHS - 1 and success_count == 0:
            print(f"\n⚠️ 已评估 {MIN_GRAPHS} 个图，均失败，提前结束")
            break
    
    # 计算统计信息
    if results:
        valid_results = [r for r in results if r['success']]
        success_rate = len(valid_results) / len(results) if results else 0
        
        if valid_results:
            avg_approx_ratio = np.mean([r['approx_ratio'] for r in valid_results])
            avg_inference_time = np.mean([r['inference_time'] for r in valid_results])
            avg_exact_weight = np.mean([r['exact_weight'] for r in results])
            avg_rl_weight = np.mean([r['rl_weight'] for r in valid_results])
            avg_edges = np.mean([r['num_edges'] for r in results])
        else:
            avg_approx_ratio = None
            avg_inference_time = None
            avg_exact_weight = None
            avg_rl_weight = None
            avg_edges = None
        
        # 保存结果
        with open(RESULTS_PATH, 'w') as f:
            json.dump(results, f, indent=2)
        
        # 打印摘要
        print("\n" + "=" * 60)
        print("评估结果摘要")
        print("=" * 60)
        print(f"总评估图数: {len(results)}")
        print(f"成功求解数: {len(valid_results)}")
        print(f"成功率: {success_rate:.2f}")
        if valid_results:
            print(f"平均近似比: {avg_approx_ratio:.3f}")
            print(f"平均精确解权重: {avg_exact_weight:.2f}")
            print(f"平均 RL 解权重: {avg_rl_weight:.2f}")
            print(f"平均推理时间: {avg_inference_time:.4f}s")
            print(f"平均边数: {avg_edges:.2f}")
        print(f"结果已保存到: {RESULTS_PATH}")
        print("=" * 60)
    else:
        print("❌ 所有评估都失败了")


if __name__ == "__main__":
    main()
