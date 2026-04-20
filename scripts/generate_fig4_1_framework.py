#!/usr/bin/env python3
"""生成论文图4.1：基于GCN与DQN的最小环基求解算法整体框架图"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

# 尝试查找系统中可用的中文字体
def get_chinese_font():
    font_list = [
        'STHeiti',
        'STKaiti',
        'SimHei',
        'PingFang SC',
        'PingFangHK SC',
        'Heiti SC',
        'Hiragino Sans GB',
        'WenQuanYi Micro Hei',
        'WenQuanYi Zen Hei',
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'Source Han Sans SC',
        'Source Han Sans CN',
        'Microsoft YaHei',
        'Arial Unicode MS',
    ]

    from matplotlib import font_manager
    available_fonts = [f.name for f in font_manager.fontManager.ttflist]

    for font in font_list:
        if font in available_fonts:
            print(f"找到中文字体: {font}")
            return font

    print("未找到中文字体，将使用英文标签")
    return None

chinese_font = get_chinese_font()

if chinese_font:
    plt.rcParams['font.family'] = [chinese_font, 'sans-serif']
else:
    plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']

plt.rcParams['axes.unicode_minus'] = False

def create_framework_figure():
    fig, ax = plt.subplots(1, 1, figsize=(15, 8))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-0.5, 8)
    ax.axis('off')
    ax.set_aspect('equal')

    fill_colors = ['#E3F2FD', '#E8F5E9', '#FFF3E0', '#F3E5F5']
    text_colors = ['#1565C0', '#2E7D32', '#E65100', '#7B1FA2']

    modules = [
        {
            'title': 'Environment\n(MCBEnv)',
            'x': 1.2,
            'subs': [
                'Candidate Cycle Gen (v2)',
                'State Maintenance',
                'Validity Mask Calculation',
                'Reward Computation'
            ],
            'color': fill_colors[0],
            'text_color': text_colors[0],
            'self_loop_text': 'env.reset() / env.step()'
        },
        {
            'title': 'Feature Encoder\n(GCN Cycle Encoder)',
            'x': 4.5,
            'subs': [
                'Node Degree Initialization',
                'Two-layer GCN (64-dim)',
                'Intra-cycle Mean Pooling',
                'Weight Concatenation + MLP'
            ],
            'color': fill_colors[1],
            'text_color': text_colors[1]
        },
        {
            'title': 'Decision Network\n(Q-Network)',
            'x': 7.8,
            'subs': [
                'Element-wise MLP (64-128-64-1)',
                'Current Q-Network',
                'Target Q-Network',
                'Epsilon-greedy Selection'
            ],
            'color': fill_colors[2],
            'text_color': text_colors[2]
        },
        {
            'title': 'Training Module\n(Trainer)',
            'x': 11.1,
            'subs': [
                'Experience Replay Buffer',
                'TD Error & Huber Loss',
                'Curriculum Learning',
                'Target Network Sync'
            ],
            'color': fill_colors[3],
            'text_color': text_colors[3]
        }
    ]

    box_width = 2.8
    box_height = 4.0
    y_center = 3.5

    for i, mod in enumerate(modules):
        x = mod['x']
        patch = FancyBboxPatch(
            (x, y_center - box_height/2),
            box_width, box_height,
            boxstyle='round,pad=0.15',
            linewidth=2,
            edgecolor='black',
            facecolor=mod['color'],
            zorder=2
        )
        ax.add_patch(patch)

        ax.text(
            x + box_width/2, y_center + box_height/2 - 0.4,
            mod['title'],
            fontsize=11, fontweight='bold',
            ha='center', va='center',
            color=mod['text_color'],
            zorder=3
        )

        for j, sub in enumerate(mod['subs']):
            ax.text(
                x + box_width/2, y_center + box_height/2 - 1.0 - j * 0.55,
                '• ' + sub,
                fontsize=9,
                ha='center', va='center',
                zorder=3
            )

        if i == 0:
            ax.annotate(
                '',
                xy=(x + box_width/2 + 0.15, y_center + box_height/2 + 0.2),
                xytext=(x + box_width/2 - 0.15, y_center + box_height/2 + 0.2),
                annotation_clip=False,
                arrowprops=dict(
                    arrowstyle='->',
                    lw=1.5,
                    color='gray',
                    connectionstyle='arc3,rad=0'
                ),
                zorder=4
            )
            ax.text(
                x + box_width/2, y_center + box_height/2 + 0.5,
                mod['self_loop_text'],
                fontsize=8,
                ha='center', va='center',
                color='gray',
                style='italic',
                zorder=3
            )

    arrow_data = [
        (3.5, y_center, 4.1, y_center, '(obs, cycle vectors, weights)', 0.35),
        (6.8, y_center, 7.3, y_center, 'Embedding Matrix E (K×64)', -0.35),
        (10.1, y_center, 3.9, y_center, 'Action a (cycle index)', 0.35),
        (2.6, y_center - box_height/2, 11.55, y_center - box_height/2, '(s, a, r, s\', done)', 0.3),
        (12.4, y_center - box_height/2, 9.25, y_center + box_height/2, 'Grad Update & Target Sync', 0.3),
    ]

    for x1, y1, x2, y2, label, label_offset in arrow_data:
        if x2 < x1:
            rad = 0.15
        else:
            rad = 0

        ax.annotate(
            '',
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle='->',
                lw=1.5,
                color='black',
                connectionstyle=f'arc3,rad={rad}'
            ),
            zorder=4
        )

        mid_x = (x1 + x2) / 2 + label_offset
        mid_y = (y1 + y2) / 2

        if abs(x2 - x1) < 0.5:
            if y2 > y1:
                rotation = 90
            else:
                rotation = -90
            ha = 'center'
        else:
            rotation = 0
            ha = 'center'

        ax.text(
            mid_x, mid_y + 0.15,
            label,
            fontsize=8,
            ha=ha, va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.8),
            zorder=5
        )

    ax.text(
        7, 7.5,
        'Framework of GCN+DQN based MCB Algorithm',
        fontsize=14,
        ha='center', va='center',
        fontweight='bold',
        zorder=3
    )

    plt.tight_layout(pad=0.5)
    output_dir = 'results/figures'
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, 'fig4_1_framework.png')
    pdf_path = os.path.join(output_dir, 'fig4_1_framework.pdf')
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    plt.close()

    png_size = os.path.getsize(png_path) / 1024
    pdf_size = os.path.getsize(pdf_path) / 1024
    print(f"\n图片已生成并保存：")
    print(f"  PNG: {png_path} ({png_size:.1f} KB)")
    print(f"  PDF: {pdf_path} ({pdf_size:.1f} KB)")

if __name__ == '__main__':
    create_framework_figure()