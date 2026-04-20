import time
import numpy as np
import networkx as nx
from typing import List
from dataclasses import dataclass

from mcb_rl.env.mcb_env import MCBEnv
from mcb_rl.agent.dqn_agent import DQNAgent
from graph.horton_baseline import horton_mcb
from mcb_rl.config import config


@dataclass
class EvalResult:
    """
    单图评估结果
    """
    basis: List  # 所选环基
    total_weight: float  # 总权重
    solve_time: float  # 求解时间（秒）
    is_valid: bool  # 是否合法（维数正确）
    num_cycles: int  # 候选环数量
    dim: int  # 环空间维数


@dataclass
class DatasetEvalResult:
    """
    数据集评估结果
    """
    avg_approx_ratio: float  # 平均近似比
    median_approx_ratio: float  # 中位近似比
    success_rate: float  # 成功率
    avg_solve_time: float  # 平均求解时间
    avg_weight: float  # 平均总权重
    num_graphs: int  # 评估图数量


class Evaluator:
    """
    评估器：负责评估训练好的智能体
    """
    
    def __init__(self, agent: DQNAgent, config=None):
        """
        初始化评估器
        
        Args:
            agent: 训练好的智能体
            config: 配置对象
        """
        self.agent = agent
        self.config = config if config is not None else __import__('mcb_rl.config').config.config
    
    def evaluate_on_graph(self, G: nx.Graph) -> EvalResult:
        """
        评估智能体在单个图上的性能
        
        Args:
            G: 输入图
        
        Returns:
            EvalResult: 评估结果
        """
        t0 = time.time()
        
        # 初始化环境
        env = MCBEnv(G)
        obs, _ = env.reset()
        obs["graph"] = G
        
        # 纯贪心策略
        done = False
        while not done:
            action = self.agent.select_action(obs, epsilon=0.0)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs["graph"] = G
            obs = next_obs
            done = terminated or truncated
        
        solve_time = time.time() - t0
        
        # 验证是否合法
        is_valid = env.current_basis.rank == env.dim
        
        # 构建结果
        result = EvalResult(
            basis=env.selected_indices,
            total_weight=env.get_current_basis_weight(),
            solve_time=solve_time,
            is_valid=is_valid,
            num_cycles=env.num_candidates,
            dim=env.dim
        )
        
        return result
    
    def evaluate_dataset(self, graphs: List[nx.Graph]) -> DatasetEvalResult:
        """
        评估智能体在数据集上的性能
        
        Args:
            graphs: 图列表
        
        Returns:
            DatasetEvalResult: 数据集评估结果
        """
        approx_ratios = []
        solve_times = []
        weights = []
        success_count = 0
        
        for G in graphs:
            # 评估RL方法
            rl_result = self.evaluate_on_graph(G)
            
            # 计算最优解（Horton算法）
            horton_result = horton_mcb(G)
            optimal_weight = horton_result.total_weight
            
            # 计算近似比
            if optimal_weight > 0:
                approx_ratio = rl_result.total_weight / optimal_weight
            else:
                approx_ratio = 1.0
            
            approx_ratios.append(approx_ratio)
            solve_times.append(rl_result.solve_time)
            weights.append(rl_result.total_weight)
            
            if rl_result.is_valid:
                success_count += 1
        
        # 计算统计量
        avg_approx_ratio = np.mean(approx_ratios)
        median_approx_ratio = np.median(approx_ratios)
        success_rate = success_count / len(graphs)
        avg_solve_time = np.mean(solve_times)
        avg_weight = np.mean(weights)
        
        result = DatasetEvalResult(
            avg_approx_ratio=avg_approx_ratio,
            median_approx_ratio=median_approx_ratio,
            success_rate=success_rate,
            avg_solve_time=avg_solve_time,
            avg_weight=avg_weight,
            num_graphs=len(graphs)
        )
        
        return result
    
    @staticmethod
    def compute_approx_ratio(G: nx.Graph, rl_weight: float, optimal_weight: float) -> float:
        """
        计算近似比
        
        Args:
            G: 输入图
            rl_weight: RL方法的总权重
            optimal_weight: 最优解的总权重
        
        Returns:
            float: 近似比
        """
        if optimal_weight > 0:
            return rl_weight / optimal_weight
        else:
            return 1.0


if __name__ == "__main__":
    """
    单元测试
    """
    print("=== 开始 Task 5 评估器测试 ===")
    
    # 测试 1: 用随机初始化的agent评估5个小图
    print("\n1. 测试随机初始化agent评估:")
    from mcb_rl.model.gnn_encoder import GNNCycleEncoder
    from mcb_rl.model.q_network import QNetwork, TargetQNetwork
    
    # 初始化组件
    encoder = GNNCycleEncoder(hidden_dim=64, embed_dim=64)
    q_network = QNetwork(embed_dim=64)
    target_network = TargetQNetwork(embed_dim=64)
    agent = DQNAgent(encoder, q_network, target_network)
    evaluator = Evaluator(agent)
    
    # 生成5个小图
    import random
    random.seed(42)
    test_graphs = []
    for i in range(5):
        # 生成ER图
        n = 6 + i
        p = 0.5
        G = nx.erdos_renyi_graph(n, p, seed=42 + i)
        for u, v in G.edges():
            G[u][v]["weight"] = round(random.uniform(1.0, 5.0), 2)
        test_graphs.append(G)
    
    # 评估
    results = []
    for i, G in enumerate(test_graphs):
        result = evaluator.evaluate_on_graph(G)
        results.append(result)
        print(f"  图 {i+1}: 节点数={G.number_of_nodes()}, 权重={result.total_weight:.3f}, 合法={result.is_valid}")
    
    print("  ✓ 评估接口无报错")
    
    # 测试 2: 验证 compute_approx_ratio
    print("\n2. 测试近似比计算:")
    G = nx.cycle_graph(3)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    
    rl_weight = 3.0  # RL方法的结果
    horton_result = horton_mcb(G)
    optimal_weight = horton_result.total_weight
    approx_ratio = Evaluator.compute_approx_ratio(G, rl_weight, optimal_weight)
    print(f"  RL权重: {rl_weight}, 最优权重: {optimal_weight}, 近似比: {approx_ratio}")
    assert abs(approx_ratio - 1.0) < 1e-6, "近似比应该为1.0"
    print("  ✓ 近似比计算正确")
    
    # 测试 3: 运行对比实验
    print("\n3. 测试对比实验:")
    from mcb_rl.eval.benchmark import run_comparison
    
    # 生成3个测试图
    compare_graphs = []
    for i in range(3):
        n = 8 + i * 2
        p = 0.4
        G = nx.erdos_renyi_graph(n, p, seed=42 + i * 10)
        for u, v in G.edges():
            G[u][v]["weight"] = round(random.uniform(1.0, 5.0), 2)
        compare_graphs.append(G)
    
    # 运行对比
    df = run_comparison(compare_graphs, agent)
    print(f"  对比结果 DataFrame 形状: {df.shape}")
    print(f"  列名: {list(df.columns)}")
    print("  ✓ 对比实验输出格式正确")
    
    # 测试 4: 验证 LaTeX 表格生成
    print("\n4. 测试 LaTeX 表格生成:")
    from mcb_rl.eval.benchmark import generate_latex_table
    
    latex_table = generate_latex_table(df)
    print(f"  LaTeX 表格长度: {len(latex_table)}")
    assert '\\hline' in latex_table, "LaTeX表格应该包含\\hline"
    assert '&' in latex_table, "LaTeX表格应该包含&符号"
    print("  ✓ LaTeX 表格生成正确")
    
    # 测试 5: 生成并保存对比图
    print("\n5. 测试图表生成:")
    from mcb_rl.eval.benchmark import plot_weight_comparison
    import os
    
    # 创建结果目录
    os.makedirs("results/figures", exist_ok=True)
    
    # 生成图表
    plot_path = "results/figures/test_plot.png"
    plot_weight_comparison(df, plot_path)
    
    # 验证文件存在
    assert os.path.exists(plot_path), "图表文件应该存在"
    print(f"  图表已保存到: {plot_path}")
    print("  ✓ 图表生成成功")
    
    print("\n=== Task 5 所有测试通过，请用户确认后继续 Task 6 ===")
