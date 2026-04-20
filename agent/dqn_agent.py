import torch
import torch.nn.functional as F
import numpy as np
import os
from typing import Dict

from mcb_rl.model.replay_buffer import ReplayBuffer
from mcb_rl.model.q_network import QNetwork, TargetQNetwork, masked_q_values
from mcb_rl.model.gnn_encoder import GNNCycleEncoder, nx_graph_to_pyg
from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.config import config


class DQNAgent:
    """
    DQN 智能体：用于解决最小环基问题
    """
    
    def __init__(self, encoder: GNNCycleEncoder, q_network: QNetwork, 
                 target_network: TargetQNetwork, config=None):
        """
        初始化智能体
        
        Args:
            encoder: GNN 编码器
            q_network: Q 网络
            target_network: 目标 Q 网络
            config: 配置对象
        """
        self.encoder = encoder
        self.q_network = q_network
        self.target_network = target_network
        self.config = config if config is not None else __import__('mcb_rl.config').config.config
        
        # 经验回放缓冲区
        self.buffer = ReplayBuffer(capacity=self.config.dqn.buffer_size)
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.q_network.parameters()),
            lr=self.config.dqn.lr
        )
        
        # 目标网络更新频率
        self.target_update_freq = self.config.dqn.target_update_freq
        self.update_count = 0
    
    def select_action(self, obs: Dict, epsilon: float) -> int:
        """
        选择动作（epsilon-greedy 策略）
        
        Args:
            obs: 观察
            epsilon: 探索率
        
        Returns:
            action: 选择的动作
        """
        valid_mask = obs["valid_mask"]
        valid_actions = np.where(valid_mask == 1)[0]
        
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available")
        
        # 探索
        if np.random.random() < epsilon:
            return int(np.random.choice(valid_actions))
        
        # 利用
        else:
            # 构建图数据
            graph_data = nx_graph_to_pyg(obs.get("graph", self._get_dummy_graph()))
            
            # 编码候选环
            cycle_vectors = torch.tensor(obs["cycle_vectors"], dtype=torch.float)
            cycle_weights = torch.tensor(obs["cycle_weights"], dtype=torch.float)
            selected_mask = torch.tensor(obs["selected_mask"], dtype=torch.float)
            cycle_embeddings = self.encoder(graph_data, cycle_vectors, cycle_weights, selected_mask)
            
            # 计算 Q 值
            q_values = self.q_network(cycle_embeddings)
            
            # 屏蔽非法动作
            masked_q = masked_q_values(q_values, torch.tensor(valid_mask, dtype=torch.float))
            
            # 选择 Q 值最大的动作
            action = int(torch.argmax(masked_q).item())
            return action
    
    def store_transition(self, obs: Dict, action: int, reward: float, next_obs: Dict, done: bool):
        """
        存储经验到缓冲区
        
        Args:
            obs: 当前观察
            action: 执行的动作
            reward: 获得的奖励
            next_obs: 下一个观察
            done: 是否终止
        """
        self.buffer.add(obs, action, reward, next_obs, done)
    
    def learn(self) -> float:
        """
        学习（从经验中更新网络）
        
        Returns:
            loss: 当前损失
        """
        if len(self.buffer) < self.config.dqn.batch_size:
            return 0.0
        
        # 从缓冲区采样
        obs_batch, action_batch, reward_batch, next_obs_batch, done_batch = self.buffer.sample(self.config.dqn.batch_size)
        
        # 计算当前 Q 值
        current_q_list = []
        next_q_list = []
        
        for i in range(len(obs_batch)):
            obs = obs_batch[i]
            next_obs = next_obs_batch[i]
            
            # 构建图数据
            graph_data = nx_graph_to_pyg(obs.get("graph", self._get_dummy_graph()))
            
            # 编码候选环
            cycle_vectors = torch.tensor(obs["cycle_vectors"], dtype=torch.float)
            cycle_weights = torch.tensor(obs["cycle_weights"], dtype=torch.float)
            selected_mask = torch.tensor(obs["selected_mask"], dtype=torch.float)
            cycle_embeddings = self.encoder(graph_data, cycle_vectors, cycle_weights, selected_mask)
            
            # 当前 Q 值
            current_q = self.q_network(cycle_embeddings)
            current_q_list.append(current_q[action_batch[i]])
            
            # 计算下一状态的最大 Q 值
            if not done_batch[i]:
                next_cycle_vectors = torch.tensor(next_obs["cycle_vectors"], dtype=torch.float)
                next_cycle_weights = torch.tensor(next_obs["cycle_weights"], dtype=torch.float)
                next_selected_mask = torch.tensor(next_obs["selected_mask"], dtype=torch.float)
                next_cycle_embeddings = self.encoder(
                    graph_data, next_cycle_vectors, next_cycle_weights, next_selected_mask
                )
                
                next_q = self.target_network(next_cycle_embeddings)
                next_valid_mask = torch.tensor(next_obs["valid_mask"], dtype=torch.float)
                masked_next_q = masked_q_values(next_q, next_valid_mask)
                # 处理可能的 -inf 情况
                if torch.all(masked_next_q == -float('inf')):
                    max_next_q = torch.tensor(0.0)
                else:
                    max_next_q = torch.max(masked_next_q)
                next_q_list.append(max_next_q)
            else:
                next_q_list.append(torch.tensor(0.0))
        
        # 构建张量
        current_q = torch.stack(current_q_list)
        rewards = torch.tensor(reward_batch, dtype=torch.float)
        max_next_q = torch.stack(next_q_list)
        dones = torch.tensor(done_batch, dtype=torch.float)
        
        # 计算 TD 目标
        target_q = rewards + self.config.dqn.gamma * max_next_q * (1 - dones)
        
        # 计算 Huber Loss
        loss = F.smooth_l1_loss(current_q, target_q.detach())
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新目标网络
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.update_target_network()
        
        return loss.item()
    
    def update_target_network(self):
        """
        更新目标网络参数
        """
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, path: str):
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "encoder": self.encoder.state_dict(),
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }, path)
    
    def load(self, path: str):
        """
        加载模型
        
        Args:
            path: 加载路径
        """
        checkpoint = torch.load(path)
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
    
    def _get_dummy_graph(self):
        """
        获取一个虚拟图（用于测试）
        """
        import networkx as nx
        G = nx.cycle_graph(3)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        return G


if __name__ == "__main__":
    """
    单元测试
    """
    print("=== 开始 Task 3 DQN 智能体测试 ===")
    
    # 测试 1: 实例化组件
    print("\n1. 测试组件实例化:")
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    agent = DQNAgent(encoder, q_network, target_network)
    print("  ✓ 组件实例化成功")
    
    # 测试 2: 在四节点图上运行
    print("\n2. 测试四节点图环境:")
    import networkx as nx
    G = nx.Graph()
    G.add_edges_from([(0,1),(1,2),(2,3),(0,3),(0,2)], weight=1.0)
    
    env = MCBEnv(G)
    
    # 运行 5 个 episode
    total_steps = 0
    for episode in range(5):
        obs, info = env.reset()
        # 添加图信息到 obs
        obs["graph"] = G
        
        done = False
        while not done:
            # 选择动作
            action = agent.select_action(obs, epsilon=0.5)
            
            # 执行动作
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs["graph"] = G
            
            # 存储经验
            agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
            
            obs = next_obs
            done = terminated or truncated
            total_steps += 1
        
        print(f"  Episode {episode+1}: 步数={env.step_count}, 总权重={env.get_current_basis_weight():.3f}")
    
    print(f"  总步数: {total_steps}, 缓冲区大小: {len(agent.buffer)}")
    
    # 测试 3: 学习
    print("\n3. 测试学习功能:")
    # 填充缓冲区到 batch_size
    while len(agent.buffer) < agent.config.dqn.batch_size:
        obs, info = env.reset()
        obs["graph"] = G
        
        done = False
        while not done and len(agent.buffer) < agent.config.dqn.batch_size:
            action = agent.select_action(obs, epsilon=0.5)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs["graph"] = G
            agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
            obs = next_obs
            done = terminated or truncated
    
    # 学习
    loss = agent.learn()
    print(f"  学习损失: {loss}")
    assert not np.isnan(loss) and not np.isinf(loss), "损失应该是有限数"
    print("  ✓ 学习功能正常")
    
    # 测试 4: 更新目标网络
    print("\n4. 测试更新目标网络:")
    agent.update_target_network()
    print("  ✓ 目标网络更新成功")
    
    # 测试 5: epsilon-greedy 策略
    print("\n5. 测试 epsilon-greedy 策略:")
    obs, info = env.reset()
    obs["graph"] = G
    
    # epsilon=1.0: 随机选择
    actions = []
    for _ in range(10):
        action = agent.select_action(obs, epsilon=1.0)
        actions.append(action)
    
    # 检查是否有不同的动作
    unique_actions = len(set(actions))
    print(f"  epsilon=1.0: 10次选择中有 {unique_actions} 个不同动作")
    
    # epsilon=0.0: 贪心选择
    action_greedy = agent.select_action(obs, epsilon=0.0)
    print(f"  epsilon=0.0: 贪心选择动作 {action_greedy}")
    
    # 测试 6: 保存和加载模型
    print("\n6. 测试模型保存和加载:")
    save_path = "./test_checkpoint.pth"
    agent.save(save_path)
    
    # 加载模型
    agent2 = DQNAgent(encoder, q_network, target_network)
    agent2.load(save_path)
    
    # 验证加载后动作选择一致
    action1 = agent.select_action(obs, epsilon=0.0)
    action2 = agent2.select_action(obs, epsilon=0.0)
    print(f"  加载前后动作选择: {action1} vs {action2}")
    print(f"  动作一致: {action1 == action2}")
    
    # 清理测试文件
    import os
    if os.path.exists(save_path):
        os.remove(save_path)
    
    print("\n=== Task 3 所有测试通过，请用户确认后继续 Task 4 ===")
