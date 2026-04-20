# MCB-RL：基于强化学习的图上最小环基求解算法

本科毕业论文配套代码

## 项目简介

本项目实现了一种基于深度强化学习（DQN）的图上最小环基（Minimum Cycle Basis，MCB）求解算法。算法将最小环基问题建模为马尔可夫决策过程（MDP），使用图神经网络（GNN）对候选环进行结构特征编码，通过训练深度 Q 网络（DQN）实现从候选环集合中自主构造高质量环基的端到端求解框架。

### 核心特性

- **GF(2) 向量空间操作**：实现环的边向量表示与线性无关性判断
- **Horton 候选环算法**：构建包含最优环基的候选环集合
- **GNN 特征编码**：使用 GCN 对图结构和环特征进行联合编码
- **DQN 决策网络**：学习选择线性无关且权重最小的环
- **Curriculum 课程学习**：从简单图到复杂图的渐进训练策略

## 目录结构

```
mcb_rl/                      # 项目根目录
├── __init__.py             # 包标识
├── config.py               # 全局配置参数（超参数、路径等）
├── agent/                  # DQN 智能体实现
│   └── dqn_agent.py       # 深度 Q 网络、动作选择、学习更新
├── env/                    # 强化学习环境
│   └── mcb_env.py         # MDP 框架：状态、动作、奖励设计
├── eval/                   # 评估模块
│   ├── benchmark.py       # 多算法对比实验
│   ├── evaluator.py       # RL 智能体性能评估
│   └── ablation_study.py   # 消融实验
├── graph/                  # 图论核心算法
│   ├── cycle_basis.py     # Horton 候选环构建
│   ├── cycle_basis_v2.py  # 候选环构建（v2版本）
│   ├── gf2_utils.py       # GF(2) 向量空间操作
│   ├── graph_generator.py # 图数据生成（ER、BA、Grid）
│   └── horton_baseline.py # Horton 精确算法（baseline）
├── model/                  # 神经网络模型
│   ├── gnn_encoder.py     # GNN 编码器（GCN+特征融合）
│   ├── q_network.py       # Q 网络与目标 Q 网络
│   └── replay_buffer.py   # 经验回放缓冲区
├── scripts/                # 实验脚本
│   ├── train.py           # 训练入口
│   ├── evaluate.py        # 评估入口
│   ├── visualize.py       # 结果可视化
│   ├── integration_test.py # 集成测试
│   ├── eval_50nodes.py    # 50节点图评估
│   ├── eval_100nodes.py  # 100节点图评估
│   └── generate_paper_figures.py  # 生成论文图表
├── train/                  # 训练流程
│   ├── trainer.py         # 主训练循环
│   └── curriculum.py     # 课程学习调度
├── checkpoints/           # 模型权重保存目录（包含 best_model.pth 软链接）
├── data/                  # 数据集存储目录
├── results/               # 实验结果输出目录
├── figures/              # 论文图表（PDF矢量图）
├── tables/               # LaTeX表格
├── logs/                 # 训练与实验日志
└── venv_mcb_rl_1/       # 虚拟环境
```

### 模块职责


| 模块       | 职责                                                  |
| ---------- | ----------------------------------------------------- |
| `graph/`   | 提供图论基础操作：环基构建、GF(2)运算、Horton算法     |
| `env/`     | 实现 RL 环境，定义 MDP 的状态空间、动作空间和奖励机制 |
| `model/`   | 实现 GNN 编码器和 Q 网络，负责特征学习与 Q 值估计     |
| `agent/`   | 实现 DQN 智能体，包含动作选择、经验存储、网络更新     |
| `train/`   | 实现训练流程，包括课程学习和模型保存                  |
| `eval/`    | 实现评估流程，计算近似比、成功率等指标                |
| `scripts/` | 提供训练、评估、可视化的命令行入口                    |

## 环境配置

### 系统要求

- Python 3.9+
- 操作系统：macOS / Linux / Windows
- 建议使用虚拟环境管理依赖

### 安装步骤

```bash
# 1. 进入项目目录
cd mcb_rl

# 2. 激活虚拟环境
source venv_mcb_rl_1/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 验证安装
python -c "import torch; import networkx; print('安装成功')"
```

### 核心依赖说明


| 库              | 版本   | 用途         |
| --------------- | ------ | ------------ |
| torch           | 2.11.0 | 深度学习框架 |
| torch-geometric | 2.7.0  | 图神经网络   |
| networkx        | 3.6.1  | 图论算法     |
| numpy           | 2.4.4  | 数值计算     |
| gymnasium       | 1.2.3  | 强化学习环境 |
| matplotlib      | 3.10.8 | 数据可视化   |

## 快速开始

### 训练模型

```bash
# 运行训练脚本
source venv_mcb_rl_1/bin/activate
PYTHONPATH=. python3 scripts/train.py --epochs 100 --graph_size 20
```

### 评估模型

```bash
# 评估训练好的模型（best_model.pth 是指向最终模型的软链接）
PYTHONPATH=. python3 scripts/evaluate.py --checkpoint checkpoints/best_model.pth

# 在 50 节点图上评估
PYTHONPATH=. python3 scripts/eval_50nodes.py

# 在 100 节点图上评估
PYTHONPATH=. python3 scripts/eval_100nodes.py
```

### 生成可视化图表

```bash
# 生成论文图表
PYTHONPATH=. python3 scripts/visualize.py --fig all

# 生成单张图表
PYTHONPATH=. python3 scripts/visualize.py --fig correctness
```

### 运行测试

```bash
# 运行集成测试
PYTHONPATH=. python3 scripts/integration_test.py

# 运行图论模块测试
PYTHONPATH=. python3 graph/gf2_utils.py
PYTHONPATH=. python3 graph/horton_baseline.py
```

## 实验结果复现

### 关键数据文件

实验结果存储在 `results/` 目录下：

```
results/
├── figures/           # 论文图表（PDF矢量图）
│   ├── fig4_1_framework.pdf       # 第四章框架图
│   ├── fig5_1_training_curve.pdf  # 训练曲线
│   ├── fig5_2_correctness.pdf    # 正确性散点图
│   ├── fig5_3_approx_ratio.pdf   # 近似比折线图
│   ├── fig5_4_time_comparison.pdf # 时间对比图
│   ├── fig5_5_ablation.pdf       # 消融柱状图
│   └── archive/                  # 旧版图片归档
├── tables/            # LaTeX表格
│   ├── table_scale_comparison.tex  # 10-25节点三方法对比
│   └── table_ablation.tex          # 消融实验数据
├── logs/              # 训练与实验日志
│   ├── training_log_20260416_102204.json  # 训练过程数据
│   ├── exp_ablation_v2.json       # 消融实验最终数据
│   └── archive/                   # 历史日志归档
├── final_data_for_paper.json  # 论文最终数据（机器可读）
├── paper_numbers.txt         # 论文可直接引用的数字
└── archive/                  # 陈旧报告归档
```

### 评估结果格式

评估脚本生成的 JSON 文件包含以下字段：

```json
{
  "graph_name": "ER_50nodes",
  "num_nodes": 50,
  "num_edges": 98,
  "cycle_space_dim": 49,
  "horton_weight": 245.30,
  "rl_weight": 248.15,
  "greedy_weight": 262.80,
  "approx_ratio": 1.012,
  "solve_time_horton": 0.85,
  "solve_time_rl": 0.12,
  "success_rate": 0.95
}
```

### 对比基线算法

- **Horton 算法**：精确算法，O(m³) 时间复杂度
- **贪心算法**：启发式算法，按权重排序选择线性无关环
- **RL 算法**：本项目实现的 DQN 方法

## 配置参数

关键超参数定义在 `config.py`：

```python
# 图生成配置
graph_type: str = "erdos_renyi"  # 图类型
graph_size: int = 20              # 节点数
graph_param: float = 0.4         # 连接概率/偏好参数

# DQN 配置
hidden_dim: int = 64              # 隐藏层维度
gamma: float = 0.99               # 折扣因子
epsilon_start: float = 1.0       # 初始探索率
epsilon_end: float = 0.05        # 最终探索率
learning_rate: float = 0.001    # 学习率
replay_buffer_size: int = 10000  # 经验回放大小
batch_size: int = 32             # 批次大小
target_update_freq: int = 100    # 目标网络更新频率
```

## 论文引用

如果你在研究中使用了本代码，请引用：

```
@misc{mcb_rl_2026,
  title={基于强化学习的图上最小环基求解算法},
  author={},
  year={2026},
  institution={}
}
```

## 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 Issue
- 发送邮件至项目维护者

## 致谢

感谢在本科毕业设计期间给予帮助的导师和同学。
