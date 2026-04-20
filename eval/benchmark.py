import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from typing import List

from graph.horton_baseline import horton_mcb
from graph.cycle_basis import greedy_mcb, build_candidate_cycles
from mcb_rl.eval.evaluator import Evaluator
from mcb_rl.agent.dqn_agent import DQNAgent


def run_comparison(graphs: List[nx.Graph], agent: DQNAgent, 
                   methods: List[str] = ['horton', 'greedy', 'rl']) -> pd.DataFrame:
    """
    对每个图、每种方法求解，返回结果表格
    
    Args:
        graphs: 图列表
        agent: RL智能体
        methods: 要比较的方法列表
    
    Returns:
        pd.DataFrame: 结果表格
    """
    results = []
    evaluator = Evaluator(agent)
    
    for i, G in enumerate(graphs):
        n = G.number_of_nodes()
        m = G.number_of_edges()
        
        for method in methods:
            if method == 'horton':
                # Horton 算法
                t0 = time.time()
                result = horton_mcb(G)
                solve_time = time.time() - t0
                total_weight = result.total_weight
                is_valid = True  # Horton 算法总是返回合法结果
            
            elif method == 'greedy':
                # 贪心算法
                t0 = time.time()
                cycles, _, _ = build_candidate_cycles(G)
                basis = greedy_mcb(cycles, n, m)
                solve_time = time.time() - t0
                total_weight = sum(c.weight for c in basis)
                is_valid = True  # 贪心算法总是返回合法结果
            
            elif method == 'rl':
                # RL 方法
                result = evaluator.evaluate_on_graph(G)
                solve_time = result.solve_time
                total_weight = result.total_weight
                is_valid = result.is_valid
            
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # 计算近似比（相对于Horton算法）
            if method != 'horton':
                horton_result = horton_mcb(G)
                optimal_weight = horton_result.total_weight
                if optimal_weight > 0:
                    approx_ratio = total_weight / optimal_weight
                else:
                    approx_ratio = 1.0
            else:
                approx_ratio = 1.0
            
            # 添加结果
            results.append({
                'graph_id': i,
                'n_nodes': n,
                'n_edges': m,
                'method': method,
                'total_weight': total_weight,
                'approx_ratio': approx_ratio,
                'solve_time': solve_time,
                'is_valid': is_valid
            })
    
    return pd.DataFrame(results)


def plot_weight_comparison(df: pd.DataFrame, save_path: str):
    """
    柱状图：不同方法在各图规模上的平均环基总权重
    
    Args:
        df: 结果表格
        save_path: 保存路径
    """
    # 按图规模和方法分组，计算平均权重
    grouped = df.groupby(['n_nodes', 'method'])['total_weight'].mean().reset_index()
    
    # 绘图
    plt.figure(figsize=(10, 6))
    sns.barplot(x='n_nodes', y='total_weight', hue='method', data=grouped)
    plt.title('不同方法的平均环基总权重')
    plt.xlabel('节点数')
    plt.ylabel('平均总权重')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_time_comparison(df: pd.DataFrame, save_path: str):
    """
    折线图：不同方法的求解时间 vs 图规模
    
    Args:
        df: 结果表格
        save_path: 保存路径
    """
    # 按图规模和方法分组，计算平均时间
    grouped = df.groupby(['n_nodes', 'method'])['solve_time'].mean().reset_index()
    
    # 绘图
    plt.figure(figsize=(10, 6))
    sns.lineplot(x='n_nodes', y='solve_time', hue='method', data=grouped, marker='o')
    plt.title('不同方法的求解时间')
    plt.xlabel('节点数')
    plt.ylabel('平均求解时间 (秒)')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_approx_ratio_distribution(df: pd.DataFrame, save_path: str):
    """
    箱线图：RL方法近似比的分布
    
    Args:
        df: 结果表格
        save_path: 保存路径
    """
    # 筛选RL方法的结果
    rl_df = df[df['method'] == 'rl']
    
    # 绘图
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='n_nodes', y='approx_ratio', data=rl_df)
    plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    plt.title('RL方法的近似比分布')
    plt.xlabel('节点数')
    plt.ylabel('近似比')
    plt.ylim(0.9, 2.0)  # 设置y轴范围，便于观察
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300)
    plt.close()


def generate_latex_table(df: pd.DataFrame) -> str:
    """
    生成论文用的 LaTeX 表格字符串
    
    Args:
        df: 结果表格
    
    Returns:
        str: LaTeX 表格字符串
    """
    # 按图规模和方法分组，计算统计量
    grouped = df.groupby(['n_nodes', 'method']).agg({
        'total_weight': 'mean',
        'approx_ratio': 'mean',
        'solve_time': 'mean',
        'is_valid': 'mean'
    }).reset_index()
    
    # 准备 LaTeX 表格
    latex = """\begin{tabular}{|c|c|c|c|c|c|}
\\hline
节点数 & 方法 & 平均总权重 & 平均近似比 & 平均时间 (s) & 成功率 \\\\
\\hline
"""
    
    # 填充表格内容
    for n in sorted(grouped['n_nodes'].unique()):
        for method in ['horton', 'greedy', 'rl']:
            row = grouped[(grouped['n_nodes'] == n) & (grouped['method'] == method)]
            if not row.empty:
                total_weight = row['total_weight'].values[0]
                approx_ratio = row['approx_ratio'].values[0]
                solve_time = row['solve_time'].values[0]
                success_rate = row['is_valid'].values[0] * 100
                
                # 方法名称映射
                method_name = {
                    'horton': 'Horton',
                    'greedy': 'Greedy',
                    'rl': 'RL'
                }[method]
                
                latex += f"{n} & {method_name} & {total_weight:.2f} & {approx_ratio:.3f} & {solve_time:.4f} & {success_rate:.1f}\\n"
        latex += "\\hline\\n"
    
    latex += "\end{tabular}"
    
    return latex
