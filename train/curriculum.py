import networkx as nx
import random
from typing import Tuple

from mcb_rl.graph.graph_generator import generate_er_graph, generate_ba_graph
from mcb_rl.config import config


class CurriculumScheduler:
    """
    课程学习调度器：根据训练阶段生成不同难度的图
    """
    
    def __init__(self, seed: int = None):
        """
        初始化课程调度器
        
        Args:
            seed: 随机种子
        """
        if seed is not None:
            random.seed(seed)
            self.seed = seed
        else:
            self.seed = config.SEED
        
        # 定义训练阶段
        self.stages = [
            {
                "name": "阶段1",
                "episode_range": (0, 500),
                "graph_types": ["er"],
                "n_range": (6, 10),
                "description": "ER图，小规模"
            },
            {
                "name": "阶段2",
                "episode_range": (500, 1500),
                "graph_types": ["er"],
                "n_range": (10, 15),
                "description": "ER图，中等规模"
            },
            {
                "name": "阶段3",
                "episode_range": (1500, float('inf')),
                "graph_types": ["er", "ba"],
                "n_range": (15, 25),
                "description": "ER图+BA图，大规模"
            }
        ]
    
    def get_graph(self, episode: int) -> nx.Graph:
        """
        根据当前episode返回对应难度的图
        
        Args:
            episode: 当前episode编号
        
        Returns:
            G: 生成的图
        """
        from graph.cycle_basis import build_candidate_cycles
        
        # 确定当前阶段
        stage = self._get_stage(episode)
        
        # 尝试生成图，直到有足够的候选环
        max_attempts = 10
        for attempt in range(max_attempts):
            # 随机选择图类型
            graph_type = random.choice(stage["graph_types"])
            
            # 随机选择节点数
            n = random.randint(stage["n_range"][0], stage["n_range"][1])
            
            # 生成图
            if graph_type == "er":
                p = config.graph_generator.er_p
                G = generate_er_graph(n, p, self.seed + episode * 100 + attempt)
            elif graph_type == "ba":
                m = config.graph_generator.ba_m_edges
                G = generate_ba_graph(n, m, self.seed + episode * 100 + attempt)
            else:
                raise ValueError(f"Unknown graph type: {graph_type}")
            
            # 检查是否有候选环
            cycles, _, _ = build_candidate_cycles(G)
            if len(cycles) > 0:
                return G
        
        # 如果所有尝试都失败，返回最后一个图（即使没有候选环）
        return G
    
    def _get_stage(self, episode: int) -> dict:
        """
        获取当前episode对应的阶段
        
        Args:
            episode: 当前episode编号
        
        Returns:
            stage: 阶段配置字典
        """
        for stage in self.stages:
            if stage["episode_range"][0] <= episode < stage["episode_range"][1]:
                return stage
        
        # 如果超过所有阶段，返回最后一个阶段
        return self.stages[-1]
    
    def get_stage_info(self, episode: int) -> str:
        """
        获取当前阶段的信息
        
        Args:
            episode: 当前episode编号
        
        Returns:
            info: 阶段信息字符串
        """
        stage = self._get_stage(episode)
        return f"{stage['name']} ({stage['description']})"
