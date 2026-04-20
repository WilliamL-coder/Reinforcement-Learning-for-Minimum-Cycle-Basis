#!/usr/bin/env python3
"""
语法检查脚本：验证修改后的文件是否有语法错误
"""

import ast
import os

# 要检查的文件列表
files_to_check = [
    'mcb_rl/graph/gf2_utils.py',
    'mcb_rl/model/gnn_encoder.py',
    'mcb_rl/model/replay_buffer.py',
    'mcb_rl/graph/cycle_basis.py',
    'mcb_rl/graph/horton_baseline.py'
]

def check_syntax(file_path):
    """检查文件的语法是否正确"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        ast.parse(content)
        print(f"✓ {file_path} 语法正确")
        return True
    except SyntaxError as e:
        print(f"✗ {file_path} 语法错误: {e}")
        return False
    except Exception as e:
        print(f"✗ {file_path} 读取错误: {e}")
        return False

def main():
    print("开始语法检查...")
    print("=" * 50)
    
    all_correct = True
    for file_path in files_to_check:
        if os.path.exists(file_path):
            if not check_syntax(file_path):
                all_correct = False
        else:
            print(f"✗ {file_path} 文件不存在")
            all_correct = False
    
    print("=" * 50)
    if all_correct:
        print("所有文件语法检查通过！")
    else:
        print("部分文件语法检查失败！")

if __name__ == "__main__":
    main()
