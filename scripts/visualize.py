#!/usr/bin/env python3
"""
可视化脚本：生成论文所需的图表
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 统一图表样式
plt.rcParams.update({
    'font.size': 14,
    'lines.linewidth': 2,
    'legend.loc': 'right',
    'figure.figsize': (10, 6)
})


def parse_args():
    """
    解析命令行参数
    
    Returns:
        args: 解析后的参数
    """
    parser = argparse.ArgumentParser(description="生成论文图表")
    
    parser.add_argument(
        "--test",
        action="store_true",
        help="使用模拟数据进行测试"
    )
    
    parser.add_argument(
        "--save-dir",
        type=str,
        default="results/figures",
        help="图表保存目录"
    )
    
    return parser.parse_args()


def generate_fig1_correctness(save_path, test=True):
    """
    图1：小图正确性验证
    
    Args:
        save_path: 保存路径
        test: 是否使用测试数据
    """
    if test:
        # 模拟数据
        num_graphs = 20
        graph_ids = np.arange(1, num_graphs + 1)
        horton_weights = np.random.uniform(10, 50, num_graphs)
        rl_weights = horton_weights * np.random.uniform(1.0, 1.2, num_graphs)
        greedy_weights = horton_weights * np.random.uniform(1.1, 1.3, num_graphs)
    else:
        # 真实数据（需要从评估结果加载）
        # 这里留空，实际使用时需要从文件加载
        pass
    
    # 绘图
    plt.figure(figsize=(12, 6))
    plt.plot(graph_ids, horton_weights, 'o-', label='Horton (Optimal)')
    plt.plot(graph_ids, rl_weights, 's-', label='RL')
    plt.plot(graph_ids, greedy_weights, '^-', label='Greedy')
    plt.title('Correctness Verification on Small Graphs')
    plt.xlabel('Graph ID')
    plt.ylabel('Total Basis Weight')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Fig1 saved to: {save_path}")


def generate_fig2_quality(save_path, test=True):
    """
    图2：不同规模图的解质量对比
    
    Args:
        save_path: 保存路径
        test: 是否使用测试数据
    """
    if test:
        # 模拟数据
        node_sizes = [10, 15, 20, 25]
        er_approx_ratios = np.array([1.05, 1.10, 1.15, 1.20])
        er_std = np.array([0.02, 0.03, 0.04, 0.05])
        ba_approx_ratios = np.array([1.03, 1.08, 1.12, 1.18])
        ba_std = np.array([0.01, 0.02, 0.03, 0.04])
    else:
        # 真实数据（需要从评估结果加载）
        pass
    
    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    # ER图
    ax1.errorbar(node_sizes, er_approx_ratios, yerr=er_std, fmt='o-', capsize=5)
    ax1.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    ax1.set_title('ER Graphs')
    ax1.set_xlabel('Number of Nodes')
    ax1.set_ylabel('Average Approximation Ratio')
    ax1.grid(alpha=0.3)
    ax1.set_ylim(0.95, 1.3)
    
    # BA图
    ax2.errorbar(node_sizes, ba_approx_ratios, yerr=ba_std, fmt='s-', capsize=5)
    ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    ax2.set_title('BA Graphs')
    ax2.set_xlabel('Number of Nodes')
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0.95, 1.3)
    
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Fig2 saved to: {save_path}")


def generate_fig3_time(save_path, test=True):
    """
    图3：求解时间对比
    
    Args:
        save_path: 保存路径
        test: 是否使用测试数据
    """
    if test:
        # 模拟数据（毫秒）
        node_sizes = [10, 15, 20, 25]
        horton_times = np.array([10, 50, 200, 800])
        rl_times = np.array([5, 8, 12, 18])
        greedy_times = np.array([2, 3, 5, 8])
    else:
        # 真实数据（需要从评估结果加载）
        pass
    
    # 绘图
    plt.figure(figsize=(10, 6))
    plt.plot(node_sizes, horton_times, 'o-', label='Horton')
    plt.plot(node_sizes, rl_times, 's-', label='RL')
    plt.plot(node_sizes, greedy_times, '^-', label='Greedy')
    plt.title('Comparison of Solution Time')
    plt.xlabel('Number of Nodes')
    plt.ylabel('Average Time (ms)')
    plt.yscale('log')
    plt.grid(alpha=0.3, which='both')
    plt.legend()
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Fig3 saved to: {save_path}")


def generate_fig4_ablation(save_path, test=True):
    """
    图4：消融实验
    
    Args:
        save_path: 保存路径
        test: 是否使用测试数据
    """
    if test:
        # 模拟数据
        methods = ['Full Model', 'No GNN', 'No Penalty']
        er_approx_ratios = np.array([1.10, 1.30, 1.20])
        ba_approx_ratios = np.array([1.08, 1.25, 1.15])
    else:
        # 真实数据（需要从评估结果加载）
        pass
    
    # 绘图
    x = np.arange(len(methods))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, er_approx_ratios, width, label='ER Graphs')
    plt.bar(x + width/2, ba_approx_ratios, width, label='BA Graphs')
    plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    plt.title('Ablation Study')
    plt.xlabel('Method')
    plt.ylabel('Approximation Ratio')
    plt.xticks(x, methods)
    plt.grid(axis='y', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Fig4 saved to: {save_path}")


def generate_fig5_training_curve(save_path, test=True):
    """
    图5：训练曲线
    
    Args:
        save_path: 保存路径
        test: 是否使用测试数据
    """
    if test:
        # 模拟数据
        episodes = np.arange(0, 1001, 50)
        loss = 100 * np.exp(-episodes / 200)
        approx_ratio = 1.5 - 0.4 * (1 - np.exp(-episodes / 300))
    else:
        # 真实数据（需要从训练日志加载）
        pass
    
    # 绘图
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Loss 曲线
    ax1.plot(episodes, loss, 'b-', label='Training Loss')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Loss', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(alpha=0.3)
    
    # 近似比曲线
    ax2 = ax1.twinx()
    ax2.plot(episodes, approx_ratio, 'r-', label='Approximation Ratio')
    ax2.set_ylabel('Approximation Ratio', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.axhline(y=1.0, color='green', linestyle='--', alpha=0.5)
    ax2.set_ylim(0.9, 1.6)
    
    # 图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='right')
    
    plt.title('Training Curve')
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Fig5 saved to: {save_path}")


def main():
    """
    主函数
    """
    args = parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    print("=" * 60)
    print("Generating Paper Figures")
    print("=" * 60)
    
    # 生成图1：小图正确性验证
    fig1_path = os.path.join(args.save_dir, "fig1_correctness.png")
    generate_fig1_correctness(fig1_path, args.test)
    
    # 生成图2：不同规模图的解质量对比
    fig2_path = os.path.join(args.save_dir, "fig2_quality.png")
    generate_fig2_quality(fig2_path, args.test)
    
    # 生成图3：求解时间对比
    fig3_path = os.path.join(args.save_dir, "fig3_time.png")
    generate_fig3_time(fig3_path, args.test)
    
    # 生成图4：消融实验
    fig4_path = os.path.join(args.save_dir, "fig4_ablation.png")
    generate_fig4_ablation(fig4_path, args.test)
    
    # 生成图5：训练曲线
    fig5_path = os.path.join(args.save_dir, "fig5_training_curve.png")
    generate_fig5_training_curve(fig5_path, args.test)
    
    # 验证文件存在
    print("\n" + "=" * 60)
    print("Verifying Figure Files")
    print("=" * 60)
    
    figure_paths = [
        fig1_path,
        fig2_path,
        fig3_path,
        fig4_path,
        fig5_path
    ]
    
    all_exist = True
    for path in figure_paths:
        if os.path.exists(path):
            print(f"✓ {os.path.basename(path)} exists")
        else:
            print(f"✗ {os.path.basename(path)} missing")
            all_exist = False
    
    print("\n" + "=" * 60)
    if all_exist:
        print("All figures generated successfully!")
        print("Figures saved to:", args.save_dir)
    else:
        print("Some figures are missing!")
    print("=" * 60)


if __name__ == "__main__":
    main()
