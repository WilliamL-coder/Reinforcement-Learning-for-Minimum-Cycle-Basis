#!/usr/bin/env python3
"""
训练入口脚本
"""
import argparse
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcb_rl.model.gnn_encoder import GNNCycleEncoder
from mcb_rl.model.q_network import QNetwork, TargetQNetwork
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.train.curriculum import CurriculumScheduler
from mcb_rl.train.trainer import Trainer
from mcb_rl.config import config


def parse_args():
    """
    解析命令行参数
    
    Returns:
        args: 解析后的参数
    """
    parser = argparse.ArgumentParser(description="训练MCB强化学习模型")
    
    parser.add_argument(
        "--episodes",
        type=int,
        default=1000,
        help="训练episode数"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    
    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints",
        help="模型保存目录"
    )
    
    parser.add_argument(
        "--load-path",
        type=str,
        default=None,
        help="加载预训练模型路径"
    )
    
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
        help="GNN隐藏层维度"
    )
    
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=64,
        help="嵌入维度"
    )
    
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="学习率"
    )
    
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="折扣因子"
    )
    
    return parser.parse_args()


def main():
    """
    主函数
    """
    args = parse_args()
    
    # 设置随机种子
    import random
    import numpy as np
    import torch
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("=" * 60)
    print("MCB 强化学习训练")
    print("=" * 60)
    print(f"训练参数:")
    print(f"  Episodes: {args.episodes}")
    print(f"  随机种子: {args.seed}")
    print(f"  保存目录: {args.save_dir}")
    print(f"  隐藏层维度: {args.hidden_dim}")
    print(f"  嵌入维度: {args.embed_dim}")
    print(f"  学习率: {args.lr}")
    print(f"  折扣因子: {args.gamma}")
    print("=" * 60)
    
    # 初始化组件
    print("\n初始化组件...")
    
    # GNN编码器
    encoder = GNNCycleEncoder(hidden_dim=args.hidden_dim, embed_dim=args.embed_dim)
    print(f"  GNN编码器: hidden_dim={args.hidden_dim}, embed_dim={args.embed_dim}")
    
    # Q网络
    q_network = QNetwork(embed_dim=args.embed_dim)
    target_network = TargetQNetwork(embed_dim=args.embed_dim)
    print(f"  Q网络: embed_dim={args.embed_dim}")
    
    # 智能体
    agent = DQNAgent(encoder, q_network, target_network)
    
    # 如果指定了加载路径，加载预训练模型
    if args.load_path:
        print(f"  加载预训练模型: {args.load_path}")
        agent.load(args.load_path)
    
    # 课程调度器
    curriculum = CurriculumScheduler(seed=args.seed)
    print(f"  课程调度器: seed={args.seed}")
    
    # 训练器
    trainer = Trainer(agent, curriculum)
    print(f"  训练器初始化完成")
    
    # 开始训练
    print("\n开始训练...")
    print("=" * 60)
    
    training_log = trainer.train(num_episodes=args.episodes)
    
    # 训练结束
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    
    # 保存最终模型
    final_model_path = os.path.join(args.save_dir, "best_model.pth")
    os.makedirs(args.save_dir, exist_ok=True)
    agent.save(final_model_path)
    print(f"最终模型已保存到: {final_model_path}")
    
    # 打印最终统计
    print("\n最终训练统计:")
    print(f"  记录的评估次数: {len(training_log['episode'])}")
    print(f"  最终近似比: {training_log['approx_ratio'][-1]:.3f}")
    print(f"  最终成功率: {training_log['success_rate'][-1]:.2f}")
    print(f"  最终平均权重: {training_log['avg_weight'][-1]:.3f}")
    print(f"  最小近似比: {min(training_log['approx_ratio']):.3f}")
    print(f"  最大成功率: {max(training_log['success_rate']):.2f}")
    
    # 打印训练曲线摘要
    print("\n训练曲线摘要:")
    print(f"  Loss范围: [{min(training_log['loss']):.4f}, {max(training_log['loss']):.4f}]")
    print(f"  近似比范围: [{min(training_log['approx_ratio']):.3f}, {max(training_log['approx_ratio']):.3f}]")
    print(f"  成功率范围: [{min(training_log['success_rate']):.2f}, {max(training_log['success_rate']):.2f}]")
    
    print("\n训练脚本执行完毕！")


if __name__ == "__main__":
    main()
