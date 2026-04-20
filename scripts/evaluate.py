#!/usr/bin/env python3
"""
评估入口脚本
"""
import argparse
import os
import sys
import networkx as nx
import random
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcb_rl.model.gnn_encoder import GNNCycleEncoder
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.eval.evaluator import Evaluator
from mcb_rl.eval.benchmark import run_comparison, plot_weight_comparison, \
                                    plot_time_comparison, plot_approx_ratio_distribution, \
                                    generate_latex_table
from mcb_rl.graph.graph_generator import generate_er_graph, generate_ba_graph
from mcb_rl.config import config


def parse_args():
    """
    解析命令行参数
    
    Returns:
        args: 解析后的参数
    """
    parser = argparse.ArgumentParser(description="评估MCB强化学习模型")
    
    parser.add_argument(
        "--model-path",
        type=str,
        default="checkpoints/best_model.pth",
        help="训练好的模型路径"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    
    parser.add_argument(
        "--num-graphs",
        type=int,
        default=20,
        help="每种图类型和规模的图数量"
    )
    
    parser.add_argument(
        "--save-dir",
        type=str,
        default="results/figures",
        help="图表保存目录"
    )
    
    return parser.parse_args()


def generate_test_dataset(num_graphs: int, seed: int) -> list:
    """
    生成标准测试集
    
    Args:
        num_graphs: 每种图类型和规模的图数量
        seed: 随机种子
    
    Returns:
        graphs: 测试图列表
    """
    graphs = []
    random.seed(seed)
    
    # ER图
    for n in [10, 15, 20, 25]:
        for i in range(num_graphs):
            G = generate_er_graph(n, 0.4, seed + n * 100 + i)
            graphs.append(G)
    
    # BA图
    for n in [10, 15, 20, 25]:
        for i in range(num_graphs):
            G = generate_ba_graph(n, 2, seed + n * 1000 + i)
            graphs.append(G)
    
    return graphs


def main():
    """
    主函数
    """
    args = parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("MCB 强化学习模型评估")
    print("=" * 60)
    print(f"评估参数:")
    print(f"  模型路径: {args.model_path}")
    print(f"  随机种子: {args.seed}")
    print(f"  每种图数量: {args.num_graphs}")
    print(f"  图表保存目录: {args.save_dir}")
    print("=" * 60)
    
    # 初始化组件
    print("\n初始化组件...")
    
    # GNN编码器
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    print(f"  GNN编码器: hidden_dim=64, embed_dim=64")
    
    # Q网络
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    print(f"  Q网络: embed_dim=64")
    
    # 智能体
    agent = DQNAgent(encoder, q_network, target_network)
    
    # 加载模型
    if os.path.exists(args.model_path):
        print(f"  加载模型: {args.model_path}")
        agent.load(args.model_path)
    else:
        print(f"  警告: 模型文件不存在，使用随机初始化的模型")
    
    # 生成测试集
    print("\n生成测试集...")
    test_graphs = generate_test_dataset(args.num_graphs, args.seed)
    print(f"  测试集大小: {len(test_graphs)} 个图")
    
    # 运行对比实验
    print("\n运行对比实验...")
    print("  比较方法: Horton, Greedy, RL")
    
    df = run_comparison(test_graphs, agent)
    print(f"  对比实验完成，结果行数: {len(df)}")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 生成图表
    print("\n生成图表...")
    
    # 权重对比图
    weight_plot_path = os.path.join(args.save_dir, "weight_comparison.png")
    plot_weight_comparison(df, weight_plot_path)
    print(f"  权重对比图: {weight_plot_path}")
    
    # 时间对比图
    time_plot_path = os.path.join(args.save_dir, "time_comparison.png")
    plot_time_comparison(df, time_plot_path)
    print(f"  时间对比图: {time_plot_path}")
    
    # 近似比分布
    ratio_plot_path = os.path.join(args.save_dir, "approx_ratio_distribution.png")
    plot_approx_ratio_distribution(df, ratio_plot_path)
    print(f"  近似比分布图: {ratio_plot_path}")
    
    # 生成LaTeX表格
    print("\n生成论文用结果表格...")
    latex_table = generate_latex_table(df)
    print("\n" + "=" * 80)
    print("论文用 LaTeX 表格:")
    print("=" * 80)
    print(latex_table)
    print("=" * 80)
    
    # 保存LaTeX表格
    latex_path = os.path.join(args.save_dir, "results_table.tex")
    with open(latex_path, 'w') as f:
        f.write(latex_table)
    print(f"\nLaTeX 表格已保存到: {latex_path}")
    
    # 打印总结统计
    print("\n" + "=" * 60)
    print("评估结果总结")
    print("=" * 60)
    
    # 按方法分组统计
    method_stats = df.groupby('method').agg({
        'approx_ratio': 'mean',
        'solve_time': 'mean',
        'is_valid': 'mean',
        'total_weight': 'mean'
    }).reset_index()
    
    for _, row in method_stats.iterrows():
        print(f"{row['method']:>10}: 近似比={row['approx_ratio']:.3f}, "
              f"时间={row['solve_time']:.4f}s, "
              f"成功率={row['is_valid']*100:.1f}%, "
              f"平均权重={row['total_weight']:.2f}")
    
    # 按图规模统计RL方法的性能
    print("\nRL方法按图规模统计:")
    rl_stats = df[df['method'] == 'rl'].groupby('n_nodes').agg({
        'approx_ratio': 'mean',
        'solve_time': 'mean',
        'is_valid': 'mean'
    }).reset_index()
    
    for _, row in rl_stats.iterrows():
        print(f"节点数 {row['n_nodes']:>2}: 近似比={row['approx_ratio']:.3f}, "
              f"时间={row['solve_time']:.4f}s, "
              f"成功率={row['is_valid']*100:.1f}%")
    
    print("\n" + "=" * 60)
    print("评估完成！")
    print("=" * 60)
    print(f"所有图表已保存到: {args.save_dir}")
    print("请在论文中使用生成的LaTeX表格和图表。")


if __name__ == "__main__":
    main()
