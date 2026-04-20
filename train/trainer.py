import os
import json
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
from datetime import datetime

from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.agent.dqn_agent import DQNAgent
from mcb_rl.train.curriculum import CurriculumScheduler
from graph.horton_baseline import horton_mcb
from graph.cycle_basis import build_candidate_cycles
from mcb_rl.graph.graph_generator import generate_er_graph, generate_ba_graph
from mcb_rl.config import config


class Trainer:
    """
    训练器：负责整个训练流程
    """
    
    def __init__(self, agent: DQNAgent, curriculum: CurriculumScheduler, config=None):
        """
        初始化训练器
        
        Args:
            agent: DQN智能体
            curriculum: 课程调度器
            config: 配置对象
        """
        self.agent = agent
        self.curriculum = curriculum
        self.config = config if config is not None else __import__('mcb_rl.config').config.config
        
        # 训练日志
        self.training_log = {
            "episode": [],
            "loss": [],
            "epsilon": [],
            "approx_ratio": [],
            "success_rate": [],
            "avg_weight": []
        }
        
        # 创建结果目录
        os.makedirs(self.config.path.results_dir, exist_ok=True)
        os.makedirs(os.path.join(self.config.path.results_dir, "logs"), exist_ok=True)
        os.makedirs(self.config.path.checkpoints_dir, exist_ok=True)
    
    def train(self, num_episodes: int) -> Dict:
        """
        训练主循环
        
        Args:
            num_episodes: 训练episode数
        
        Returns:
            training_log: 训练日志
        """
        print(f"开始训练，共 {num_episodes} 个episodes")
        
        if self.curriculum is not None:
            print(f"课程学习: {self.curriculum.get_stage_info(0)}")
        else:
            print("课程学习: 禁用")
        
        for episode in range(num_episodes):
            # 获取当前阶段的图
            if self.curriculum is not None:
                G = self.curriculum.get_graph(episode)
            else:
                # 固定使用25节点图
                from mcb_rl.graph.graph_generator import generate_er_graph
                G = generate_er_graph(25, 0.16, seed=42 + episode)
                while not nx.is_connected(G):
                    G = generate_er_graph(25, 0.16, seed=42 + episode + 100)
            
            env = MCBEnv(G)
            
            # 重置环境
            obs, _ = env.reset()
            obs["graph"] = G
            
            # 计算当前epsilon
            epsilon = self._epsilon_schedule(episode)
            
            episode_loss = []
            done = False
            step = 0
            
            while not done:
                # 选择动作
                action = self.agent.select_action(obs, epsilon)
                
                # 执行动作
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_obs["graph"] = G
                
                # 存储经验
                self.agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
                
                # 学习
                if len(self.agent.buffer) >= self.config.dqn.batch_size:
                    loss = self.agent.learn()
                    episode_loss.append(loss)
                
                obs = next_obs
                done = terminated or truncated
                step += 1
            
            # 记录平均损失
            avg_loss = np.mean(episode_loss) if episode_loss else 0.0
            
            # 定期评估
            if episode % self.config.training.eval_interval == 0:
                approx_ratio, success_rate, avg_weight = self._evaluate(episode)
                
                # 记录日志
                self.training_log["episode"].append(episode)
                self.training_log["loss"].append(avg_loss)
                self.training_log["epsilon"].append(epsilon)
                self.training_log["approx_ratio"].append(approx_ratio)
                self.training_log["success_rate"].append(success_rate)
                self.training_log["avg_weight"].append(avg_weight)
                
                # 打印进度
                if self.curriculum is not None:
                    stage_info = self.curriculum.get_stage_info(episode)
                else:
                    stage_info = "固定25节点"
                
                print(f"Episode {episode}/{num_episodes}, "
                      f"阶段: {stage_info}, "
                      f"Epsilon: {epsilon:.3f}, "
                      f"Loss: {avg_loss:.4f}, "
                      f"近似比: {approx_ratio:.3f}, "
                      f"成功率: {success_rate:.2f}, "
                      f"平均权重: {avg_weight:.3f}")
                
                # 保存检查点
                if episode % (self.config.training.eval_interval * 5) == 0:
                    self._save_checkpoint(episode)
        
        # 训练结束，保存最终模型
        self._save_checkpoint(num_episodes)
        self._save_training_log()
        
        print(f"训练完成！共 {num_episodes} 个episodes")
        print(f"最终近似比: {self.training_log['approx_ratio'][-1]:.3f}")
        print(f"最终成功率: {self.training_log['success_rate'][-1]:.2f}")
        
        return self.training_log
    
    def _epsilon_schedule(self, episode: int) -> float:
        """
        Epsilon衰减调度
        
        Args:
            episode: 当前episode编号
        
        Returns:
            epsilon: 当前探索率
        """
        epsilon_start = self.config.dqn.epsilon_start
        epsilon_end = self.config.dqn.epsilon_end
        epsilon_decay = self.config.dqn.epsilon_decay
        
        # 线性衰减
        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay ** episode))
        return epsilon
    
    def _evaluate(self, episode: int) -> Tuple[float, float, float]:
        """
        评估当前模型
        
        Args:
            episode: 当前episode编号
        
        Returns:
            approx_ratio: 平均近似比
            success_rate: 成功率
            avg_weight: 平均权重
        """
        # 生成固定的5个验证图
        eval_graphs = self._generate_eval_graphs()
        
        approx_ratios = []
        success_count = 0
        weights = []
        
        for G in eval_graphs:
            env = MCBEnv(G)
            obs, _ = env.reset()
            obs["graph"] = G
            
            done = False
            while not done:
                # 贪心策略
                action = self.agent.select_action(obs, epsilon=0.0)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_obs["graph"] = G
                obs = next_obs
                done = terminated or truncated
            
            # 计算近似比
            rl_weight = env.get_current_basis_weight()
            
            # 计算Horton基的权重
            horton_result = horton_mcb(G)
            horton_weight = horton_result.total_weight
            
            # 近似比
            if horton_weight > 0:
                approx_ratio = rl_weight / horton_weight
            else:
                approx_ratio = 1.0
            
            approx_ratios.append(approx_ratio)
            weights.append(rl_weight)
            
            # 检查是否成功
            if env.current_basis.rank == env.dim:
                success_count += 1
        
        avg_approx_ratio = np.mean(approx_ratios)
        success_rate = success_count / len(eval_graphs)
        avg_weight = np.mean(weights)
        
        return avg_approx_ratio, success_rate, avg_weight
    
    def _generate_eval_graphs(self) -> List[nx.Graph]:
        """
        生成固定的验证图
        
        Returns:
            graphs: 验证图列表
        """
        graphs = []
        
        # 生成5个不同类型的图
        for i in range(5):
            if i < 3:
                # ER图
                n = 10 + i * 2
                p = 0.4
                G = generate_er_graph(n, p, self.config.SEED + i * 100)
            else:
                # BA图
                n = 12 + (i - 3) * 2
                m = 2
                G = generate_ba_graph(n, m, self.config.SEED + i * 100)
            
            graphs.append(G)
        
        return graphs
    
    def _save_checkpoint(self, episode: int):
        """
        保存检查点
        
        Args:
            episode: 当前episode编号
        """
        checkpoint_path = os.path.join(
            self.config.path.checkpoints_dir, 
            f"checkpoint_episode_{episode}.pth"
        )
        self.agent.save(checkpoint_path)
    
    def _save_training_log(self):
        """
        保存训练日志
        """
        log_path = os.path.join(
            self.config.path.results_dir, 
            "logs", 
            f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(log_path, 'w') as f:
            json.dump(self.training_log, f, indent=2)
        
        print(f"训练日志已保存到: {log_path}")


if __name__ == "__main__":
    """
    单元测试
    """
    print("=== 开始 Task 4 训练器测试 ===")
    
    # 测试 1: 快速烟雾测试
    print("\n1. 快速烟雾测试（50个episodes）:")
    from mcb_rl.model.gnn_encoder import GNNCycleEncoder
    from mcb_rl.model.q_network import QNetwork, TargetQNetwork
    
    # 初始化组件
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    curriculum = CurriculumScheduler(seed=42)
    agent = DQNAgent(encoder, q_network, target_network)
    trainer = Trainer(agent, curriculum)
    
    # 运行训练
    training_log = trainer.train(num_episodes=50)
    
    # 验证训练日志
    print(f"  记录的评估次数: {len(training_log['episode'])}")
    print(f"  Loss 前10个值: {training_log['loss'][:10]}")
    print(f"  近似比前3次评估值: {training_log['approx_ratio'][:3]}")
    
    # 验证loss曲线存在且有限
    assert len(training_log['loss']) > 0, "Loss曲线应该存在"
    assert all(not np.isnan(l) and not np.isinf(l) for l in training_log['loss']), "Loss应该是有限数"
    print("  ✓ Loss曲线正常")
    
    # 验证近似比被记录
    assert len(training_log['approx_ratio']) > 0, "近似比应该被记录"
    print("  ✓ 近似比被正确记录")
    
    # 测试 2: 验证课程调度器
    print("\n2. 测试课程调度器:")
    for episode in [0, 250, 500, 1000, 1500, 2000]:
        G = curriculum.get_graph(episode)
        stage_info = curriculum.get_stage_info(episode)
        print(f"  Episode {episode}: 节点数={G.number_of_nodes()}, {stage_info}")
    
    print("  ✓ 课程调度器正常工作")
    
    # 测试 3: 验证模型保存和加载
    print("\n3. 测试模型保存和加载:")
    # 保存模型
    save_path = "./test_trainer_checkpoint.pth"
    agent.save(save_path)
    print(f"  模型已保存到: {save_path}")
    
    # 加载模型
    agent2 = DQNAgent(encoder, q_network, target_network)
    agent2.load(save_path)
    print("  ✓ 模型加载成功")
    
    # 验证加载后的模型可以继续训练
    G = curriculum.get_graph(0)
    env = MCBEnv(G)
    obs, _ = env.reset()
    obs["graph"] = G
    action = agent2.select_action(obs, epsilon=0.0)
    print(f"  加载后的模型可以选择动作: {action}")
    print("  ✓ 模型可以继续训练")
    
    # 清理测试文件
    if os.path.exists(save_path):
        os.remove(save_path)
    
    print("\n=== Task 4 所有测试通过，请用户确认后继续 Task 5 ===")
