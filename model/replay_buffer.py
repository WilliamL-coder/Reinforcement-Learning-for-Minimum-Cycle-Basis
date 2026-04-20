import numpy as np
import torch
from typing import Dict, List, Tuple, Any
from collections import deque


class ReplayBuffer:
    """
    简单的经验回放缓冲区（均匀采样）
    """
    
    def __init__(self, capacity: int = 10000):
        """初始化经验回放缓冲区"""

        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def add(self, obs: Dict, action: int, reward: float, next_obs: Dict, done: bool):
        """添加经验到缓冲区"""

        self.buffer.append((obs, action, reward, next_obs, done))
    
    def sample(self, batch_size: int) -> Tuple[List[Dict], List[int], List[float], List[Dict], List[bool]]:
        """从缓冲区中采样批次"""

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        obs_batch = [item[0] for item in batch]
        action_batch = [item[1] for item in batch]
        reward_batch = [item[2] for item in batch]
        next_obs_batch = [item[3] for item in batch]
        done_batch = [item[4] for item in batch]
        
        return obs_batch, action_batch, reward_batch, next_obs_batch, done_batch
    
    def __len__(self) -> int:
        """返回当前缓冲区中的经验数量"""

        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区（基于优先级采样）
    """
    
    def __init__(self, capacity: int = 10000, alpha: float = 0.6, beta: float = 0.4):
        """初始化优先经验回放缓冲区"""

        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
    
    def add(self, obs: Dict, action: int, reward: float, next_obs: Dict, done: bool):
        """添加经验到缓冲区"""

        # 新经验的优先级设为当前最大优先级或1.0
        max_priority = max(self.priorities) if self.priorities else 1.0
        self.buffer.append((obs, action, reward, next_obs, done))
        self.priorities.append(max_priority)
    
    def sample(self, batch_size: int) -> Tuple[List[Dict], List[int], List[float], List[Dict], List[bool], List[float], List[int]]:
        """从缓冲区中按优先级采样批次"""

        if len(self.buffer) == 0:
            raise ValueError("Buffer is empty")
        
        # 计算采样概率
        priorities = np.array(self.priorities, dtype=np.float32)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # 采样
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        obs_batch = [item[0] for item in batch]
        action_batch = [item[1] for item in batch]
        reward_batch = [item[2] for item in batch]
        next_obs_batch = [item[3] for item in batch]
        done_batch = [item[4] for item in batch]
        
        # 计算重要性采样权重
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()
        
        return obs_batch, action_batch, reward_batch, next_obs_batch, done_batch, weights.tolist(), indices.tolist()
    
    def update_priorities(self, indices: List[int], priorities: List[float]):
        """更新采样经验的优先级"""

        for i, priority in zip(indices, priorities):
            if 0 <= i < len(self.priorities):
                self.priorities[i] = priority
    
    def __len__(self) -> int:
        """返回当前缓冲区中的经验数量"""

        return len(self.buffer)
