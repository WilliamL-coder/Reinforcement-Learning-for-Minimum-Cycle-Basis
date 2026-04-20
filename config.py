from dataclasses import dataclass, field


@dataclass
class GraphGeneratorConfig:
    """图生成配置"""
    # ER图参数
    er_n_range: tuple = (10, 50)  # ER图节点数范围
    er_p: float = 0.3  # ER图连接概率
    # BA图参数
    ba_n_range: tuple = (10, 50)  # BA图节点数范围
    ba_m_edges: int = 2  # BA图每个新节点添加的边数
    # 网格图参数
    grid_rows_range: tuple = (3, 10)  # 网格图行数范围
    grid_cols_range: tuple = (3, 10)  # 网格图列数范围
    # 边权重参数
    weight_range: tuple = (1, 10)  # 边权重范围


@dataclass
class DQNConfig:
    """DQN算法配置"""
    lr: float = 1e-4  # 降低学习率
    gamma: float = 0.99  # 折扣因子
    epsilon_start: float = 1.0  # ε-贪婪策略起始值
    epsilon_end: float = 0.01  # ε-贪婪策略结束值
    epsilon_decay: float = 0.995  # ε-贪婪策略衰减率
    batch_size: int = 64  # 批量大小
    buffer_size: int = 10000  # 经验回放缓冲区大小
    target_update_freq: int = 10  # 目标网络更新频率


@dataclass
class TrainingConfig:
    """训练配置"""
    max_episodes: int = 2000  # 增加训练 episode 数量
    max_steps_per_episode: int = 100  # 每个 episode 最大步数
    eval_interval: int = 100  # 评估间隔


@dataclass
class PathConfig:
    """路径配置"""
    checkpoints_dir: str = "checkpoints"  # 模型检查点目录
    results_dir: str = "results"  # 结果目录
    data_dir: str = "data/generated"  # 数据目录


@dataclass
class Config:
    """总配置类"""
    graph_generator: GraphGeneratorConfig = field(default_factory=GraphGeneratorConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    path: PathConfig = field(default_factory=PathConfig)
    SEED: int = 42  # 随机种子


# 全局配置实例
config = Config()
