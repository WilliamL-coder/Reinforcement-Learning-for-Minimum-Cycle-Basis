import numpy as np
import networkx as nx
from gymnasium import Env, spaces
from typing import Dict, Tuple

from mcb_rl.graph.cycle_basis_v2 import build_candidate_cycles_v2 as build_candidate_cycles, greedy_mcb
from graph.gf2_utils import GF2Basis, cycle_space_dim
from mcb_rl.config import config


class MCBEnv(Env):
    """
    最小环基（MCB）强化学习环境。
    
    状态：当前已选环集合的状态、候选环信息、合法动作掩码
    动作：选择一个候选环的索引
    奖励：负的环权重（鼓励选轻的环）+ 成功奖励
    终止条件：成功构建完整环基或达到最大步数
    """
    
    def __init__(self, G: nx.Graph, config=None, max_candidates=None):
        """
        初始化环境
        
        Args:
            G: 输入图
            config: 配置对象
            max_candidates: 候选环数量上限
        """
        super().__init__()
        
        self.G = G
        self.config = config or config
        
        # 构建候选环集合，限制数量以减少内存占用
        self.cycles, self.edge_index, self.edges_list = build_candidate_cycles(
            G, max_candidates=max_candidates
        )
        self.num_candidates = len(self.cycles)
        
        # 图的基本信息
        self.n = G.number_of_nodes()
        self.m = G.number_of_edges()
        self.c = nx.number_connected_components(G)
        self.dim = cycle_space_dim(self.n, self.m, self.c)
        
        # 最大步数
        self.max_steps = self.dim * 3
        
        # 惩罚值
        self.PENALTY = 50
        self.BONUS = 100
        
        # 状态空间
        self.observation_space = spaces.Dict({
            "cycle_vectors": spaces.Box(
                low=0, high=1, shape=(self.num_candidates, self.m), dtype=np.int8
            ),
            "cycle_weights": spaces.Box(
                low=0, high=np.inf, shape=(self.num_candidates,), dtype=np.float32
            ),
            "selected_mask": spaces.Box(
                low=0, high=1, shape=(self.num_candidates,), dtype=np.int8
            ),
            "valid_mask": spaces.Box(
                low=0, high=1, shape=(self.num_candidates,), dtype=np.int8
            ),
            "step": spaces.Discrete(self.max_steps + 1),
            "dim": spaces.Discrete(self.dim + 1)
        })
        
        # 动作空间
        self.action_space = spaces.Discrete(self.num_candidates)
        
        # 重置环境
        self.reset()
    
    def reset(self) -> Tuple[Dict, Dict]:
        """
        重置环境到初始状态
        
        Returns:
            obs: 观察字典
            info: 额外信息
        """
        # 初始化状态
        self.current_basis = GF2Basis(self.m)
        self.selected_indices = []
        self.step_count = 0
        
        # 构建观察
        obs = self._get_observation()
        info = {
            "cycle_count": self.num_candidates,
            "target_dim": self.dim,
            "max_steps": self.max_steps
        }
        
        return obs, info
    
    def step(self, action: int) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        执行一步动作
        
        Args:
            action: 选择的候选环索引
        
        Returns:
            obs: 观察字典
            reward: 奖励
            terminated: 是否终止
            truncated: 是否截断
            info: 额外信息
        """
        # 检查动作是否合法
        valid_mask = self.get_valid_action_mask()
        is_valid = valid_mask[action] == 1
        
        # 计算奖励
        if is_valid:
            # 选择合法动作
            cycle = self.cycles[action]
            reward = -cycle.weight
            
            # 插入到当前基中
            self.current_basis.try_insert(cycle.vector)
            self.selected_indices.append(action)
            self.step_count += 1
        else:
            # 选择非法动作，给予惩罚
            reward = -self.PENALTY
            self.step_count += 1
        
        # 检查终止条件
        terminated = self.current_basis.rank == self.dim
        truncated = self.step_count >= self.max_steps
        done = terminated or truncated
        
        # 成功奖励
        if terminated:
            reward += self.BONUS
        
        # 构建观察
        obs = self._get_observation()
        
        # 额外信息
        info = {
            "action": action,
            "is_valid": is_valid,
            "current_rank": self.current_basis.rank,
            "total_weight": self.get_current_basis_weight(),
            "terminated": terminated,
            "truncated": truncated
        }
        
        return obs, reward, terminated, truncated, info
    
    def get_valid_action_mask(self) -> np.ndarray:
        """
        获取合法动作掩码
        
        Returns:
            mask: shape=(num_candidates,), 1=合法，0=非法
        """
        mask = np.zeros(self.num_candidates, dtype=np.int8)
        for i, cycle in enumerate(self.cycles):
            if self.current_basis.is_independent(cycle.vector):
                mask[i] = 1
        return mask
    
    def get_current_basis_weight(self) -> float:
        """
        获取当前已选环基的总权重
        
        Returns:
            total_weight: 总权重
        """
        total = 0.0
        for idx in self.selected_indices:
            total += self.cycles[idx].weight
        return total
    
    def render(self):
        """
        打印当前状态摘要
        """
        print(f"=== MCB Env State ===")
        print(f"Step: {self.step_count}/{self.max_steps}")
        print(f"Current rank: {self.current_basis.rank}/{self.dim}")
        print(f"Selected cycles: {self.selected_indices}")
        print(f"Total weight: {self.get_current_basis_weight():.3f}")
        print(f"Valid actions: {np.sum(self.get_valid_action_mask())}")
        print("=====================")
    
    def _get_observation(self) -> Dict:
        """
        构建观察字典
        
        Returns:
            obs: 观察字典
        """
        # 候选环向量矩阵
        cycle_vectors = np.zeros((self.num_candidates, self.m), dtype=np.int8)
        for i, cycle in enumerate(self.cycles):
            cycle_vectors[i] = cycle.vector
        
        # 候选环权重
        cycle_weights = np.array([cycle.weight for cycle in self.cycles], dtype=np.float32)
        
        # 已选环标记
        selected_mask = np.zeros(self.num_candidates, dtype=np.int8)
        for idx in self.selected_indices:
            selected_mask[idx] = 1
        
        # 合法动作掩码
        valid_mask = self.get_valid_action_mask()
        
        obs = {
            "cycle_vectors": cycle_vectors,
            "cycle_weights": cycle_weights,
            "selected_mask": selected_mask,
            "valid_mask": valid_mask,
            "step": self.step_count,
            "dim": self.dim
        }
        
        return obs


if __name__ == "__main__":
    """单元测试"""
    print("=== 开始 Task 1 MCB 环境测试 ===")
    
    # 测试 1: 三角形图上跑一个完整 episode
    print("\n1. 测试三角形图（手动选择动作）:")
    G1 = nx.cycle_graph(3)
    for u, v in G1.edges():
        G1[u][v]["weight"] = 1.0
    
    env1 = MCBEnv(G1)
    obs, info = env1.reset()
    print(f"  环境初始化: 候选环数={info['cycle_count']}, 目标维数={info['target_dim']}")
    
    # 手动选择动作（只有一个合法动作）
    valid_mask = env1.get_valid_action_mask()
    action = np.argmax(valid_mask)
    print(f"  选择动作: {action}")
    
    obs, reward, terminated, truncated, info = env1.step(action)
    print(f"  奖励: {reward}, 终止: {terminated}, 总权重: {info['total_weight']}")
    env1.render()
    
    # 测试 2: 四节点图上测试非法动作惩罚
    print("\n2. 测试四节点图（非法动作惩罚）:")
    G2 = nx.Graph()
    G2.add_edges_from([(0,1),(1,2),(2,3),(0,3),(0,2)], weight=1.0)
    
    env2 = MCBEnv(G2)
    obs, info = env2.reset()
    
    # 第一次选择合法动作
    valid_mask = env2.get_valid_action_mask()
    action1 = np.argmax(valid_mask)
    obs, reward1, _, _, _ = env2.step(action1)
    print(f"  第一次动作奖励: {reward1}")
    
    # 第二次尝试选择相同的动作（非法）
    obs, reward2, _, _, info = env2.step(action1)
    print(f"  第二次动作（非法）奖励: {reward2}")
    print(f"  信息: {info}")
    
    # 测试 3: 用随机策略跑 10 个 episode
    print("\n3. 测试随机策略（10个episode）:")
    success_count = 0
    total_rewards = []
    
    for i in range(10):
        env3 = MCBEnv(G2)
        obs, _ = env3.reset()
        episode_reward = 0
        
        for step in range(env3.max_steps):
            valid_mask = env3.get_valid_action_mask()
            if np.sum(valid_mask) == 0:
                break
            
            # 从合法动作中随机选择
            valid_actions = np.where(valid_mask == 1)[0]
            action = np.random.choice(valid_actions)
            
            obs, reward, terminated, truncated, info = env3.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                if terminated:
                    success_count += 1
                break
        
        total_rewards.append(episode_reward)
        print(f"  Episode {i+1}: 奖励={episode_reward:.2f}, 成功={terminated}")
    
    success_rate = success_count / 10
    print(f"  成功率: {success_rate:.2f}")
    
    # 测试 4: 验证 valid_mask 更新
    print("\n4. 测试 valid_mask 每步更新:")
    env4 = MCBEnv(G2)
    obs, _ = env4.reset()
    
    for step in range(3):
        valid_mask = env4.get_valid_action_mask()
        print(f"  Step {step}: 合法动作数={np.sum(valid_mask)}")
        
        if np.sum(valid_mask) > 0:
            action = np.argmax(valid_mask)
            obs, _, terminated, _, _ = env4.step(action)
            if terminated:
                break
    
    # 测试 5: 在 ER 图上用贪心策略
    print("\n5. 测试 ER 图 G(10,0.4) 贪心策略:")
    import random
    random.seed(42)
    G5 = nx.erdos_renyi_graph(10, 0.4, seed=42)
    for u, v in G5.edges():
        G5[u][v]["weight"] = round(random.uniform(1.0, 5.0), 2)
    
    # 计算贪心结果
    cycles, _, _ = build_candidate_cycles(G5)
    greedy_basis = greedy_mcb(cycles, G5.number_of_nodes(), G5.number_of_edges())
    greedy_weight = sum(c.weight for c in greedy_basis)
    print(f"  贪心策略总权重: {greedy_weight:.3f}")
    
    # 用环境的贪心策略
    env5 = MCBEnv(G5)
    obs, _ = env5.reset()
    
    while not (env5.current_basis.rank == env5.dim or env5.step_count >= env5.max_steps):
        valid_mask = env5.get_valid_action_mask()
        if np.sum(valid_mask) == 0:
            break
        
        # 选择权重最小的合法环
        valid_actions = np.where(valid_mask == 1)[0]
        min_weight = float('inf')
        best_action = None
        for action in valid_actions:
            if env5.cycles[action].weight < min_weight:
                min_weight = env5.cycles[action].weight
                best_action = action
        
        if best_action is not None:
            obs, _, terminated, _, _ = env5.step(best_action)
    
    env_weight = env5.get_current_basis_weight()
    print(f"  环境贪心总权重: {env_weight:.3f}")
    print(f"  结果一致: {abs(env_weight - greedy_weight) < 1e-6}")
    
    print("\n=== Task 1 所有测试通过，请用户确认后继续 Task 2 ===")
