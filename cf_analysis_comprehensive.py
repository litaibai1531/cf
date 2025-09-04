#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CF数据综合分析脚本
支持原始DCS数据和构造后的CF数据分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import sys
import os
from pathlib import Path

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

def analyze_cf_column(cf_values, col_name):
    """分析单个CF列的统计特性"""
    print(f"\n=== {col_name} 分析 ===")
    print(f"数据点数: {len(cf_values)}")
    print(f"缺失值: {cf_values.isna().sum()}")
    print(f"范围: [{cf_values.min():.4f}, {cf_values.max():.4f}]")
    print(f"均值: {cf_values.mean():.4f}")
    print(f"标准差: {cf_values.std():.4f}")
    print(f"中位数: {cf_values.median():.4f}")
    
    # 物理合理性检查
    in_range_01 = ((cf_values >= 0) & (cf_values <= 1)).sum()
    reasonable_range = ((cf_values >= 0.2) & (cf_values <= 0.8)).sum()
    
    print(f"在[0,1]范围内: {in_range_01}/{len(cf_values)} ({in_range_01/len(cf_values)*100:.1f}%)")
    print(f"在合理运行范围[0.2,0.8]: {reasonable_range}/{len(cf_values)} ({reasonable_range/len(cf_values)*100:.1f}%)")
    
    # 变化特征
    cf_diff = cf_values.diff().dropna()
    large_jumps = (abs(cf_diff) > 0.02).sum()
    print(f"大幅变化点(>0.02): {large_jumps}")
    
    return {
        'name': col_name,
        'count': len(cf_values),
        'missing': cf_values.isna().sum(),
        'min': cf_values.min(),
        'max': cf_values.max(),
        'mean': cf_values.mean(),
        'std': cf_values.std(),
        'in_range_01': in_range_01/len(cf_values),
        'reasonable_range': reasonable_range/len(cf_values),
        'large_jumps': large_jumps
    }

def analyze_raw_dcs_data(file_path):
    """分析原始DCS数据"""
    print("=== 原始DCS数据分析 ===")
    data = pd.read_csv(file_path)
    print(f"数据维度: {data.shape}")
    print(f"列名: {data.columns.tolist()}")
    
    # 分析关键温度列
    temp_cols = [col for col in data.columns if 'TE_' in col]
    if temp_cols:
        print(f"\n温度测点: {temp_cols}")
        for col in temp_cols[:3]:  # 分析前3个温度测点
            values = pd.to_numeric(data[col], errors='coerce').dropna()
            if len(values) > 0:
                print(f"{col}: 范围[{values.min():.1f}, {values.max():.1f}], 均值{values.mean():.1f}")
    
    # 分析流量列
    flow_cols = [col for col in data.columns if 'FT_' in col]
    if flow_cols:
        print(f"\n流量测点: {flow_cols}")
        for col in flow_cols[:3]:
            values = pd.to_numeric(data[col], errors='coerce').dropna()
            if len(values) > 0:
                print(f"{col}: 范围[{values.min():.1f}, {values.max():.1f}], 均值{values.mean():.1f}")
    
    return data

def analyze_cf_data(file_path):
    """分析构造后的CF数据"""
    print("\n=== CF数据分析 ===")
    try:
        cf_data = pd.read_csv(file_path)
        print(f"CF数据维度: {cf_data.shape}")
        print(f"CF数据列名: {cf_data.columns.tolist()}")
        
        # 检查可能的CF列名
        cf_columns = [col for col in cf_data.columns if 'cf' in col.lower() or 'CF' in col]
        print(f"发现的CF相关列: {cf_columns}")
        
        results = []
        # 分析CF列 - 根据实际列名动态调整
        if cf_columns:
            for cf_col in cf_columns:
                cf_values = cf_data[cf_col].dropna()
                if len(cf_values) > 0:
                    result = analyze_cf_column(cf_values, cf_col)
                    results.append(result)
        else:
            print("警告: 未找到CF相关列，尝试分析数值列...")
            # 如果没有CF列，分析所有数值列（可能是构造的CF值）
            numeric_cols = cf_data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if col not in ['index', 'Unnamed: 0']:  # 排除索引列
                    values = cf_data[col].dropna()
                    if len(values) > 0 and values.std() > 1e-6:  # 排除常数列
                        result = analyze_cf_column(values, col)
                        results.append(result)
        
        # 可视化
        if results:
            visualize_cf_data(cf_data, cf_columns if cf_columns else [r['name'] for r in results[:2]])
        
        return cf_data, results
        
    except FileNotFoundError:
        print(f"CF数据文件不存在: {file_path}")
        return None, []
    except Exception as e:
        print(f"读取CF数据失败: {e}")
        return None, []

def visualize_cf_data(cf_data, cf_columns):
    """可视化CF数据"""
    if not cf_columns:
        return
        
    n_cols = min(len(cf_columns), 2)
    fig, axes = plt.subplots(2, n_cols, figsize=(15, 10))
    if n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i, cf_col in enumerate(cf_columns[:n_cols]):
        if cf_col in cf_data.columns:
            cf_values = cf_data[cf_col].dropna()
            
            # 时间序列
            axes[0, i].plot(cf_values.index[:min(1000, len(cf_values))], 
                           cf_values.iloc[:min(1000, len(cf_values))], 
                           alpha=0.7, label=cf_col)
            axes[0, i].set_title(f'{cf_col} 时间序列(前1000点)')
            axes[0, i].set_ylabel('清洁因子')
            axes[0, i].legend()
            axes[0, i].grid(True)
            
            # 分布
            axes[1, i].hist(cf_values, bins=50, alpha=0.7, edgecolor='black')
            axes[1, i].set_title(f'{cf_col} 分布')
            axes[1, i].set_xlabel('清洁因子')
            axes[1, i].set_ylabel('频次')
            axes[1, i].grid(True)
    
    plt.tight_layout()
    plt.savefig('cf_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("\n可视化结果已保存为: cf_comprehensive_analysis.png")

def generate_recommendations(results):
    """生成改进建议"""
    print("\n=== 改进建议 ===")
    
    for result in results:
        print(f"\n{result['name']}:")
        
        # 检查值域范围
        if result['max'] > 1.0 or result['min'] < 0.0:
            print("  ⚠️  值域超出[0,1]，建议改进归一化算法")
        
        # 检查合理性
        if result['reasonable_range'] < 0.8:
            print(f"  ⚠️  仅{result['reasonable_range']*100:.1f}%数据在合理范围，建议调整CF构造参数")
        
        # 检查变化特征
        if result['large_jumps'] > len(result) * 0.05:
            print("  ⚠️  大幅跳变较多，建议增加平滑处理")
        
        # 检查标准差
        if result['std'] < 0.01:
            print("  ⚠️  标准差过小，CF区分度不足")
        elif result['std'] > 0.2:
            print("  ⚠️  标准差过大，建议增加稳定性")
        
        if (result['in_range_01'] > 0.95 and 
            result['reasonable_range'] > 0.8 and 
            0.01 <= result['std'] <= 0.2):
            print("  ✅  CF构造质量良好")

def main():
    """主函数"""
    base_dir = Path(__file__).parent
    
    # 分析原始数据
    raw_file = base_dir / "xinan_completed_data.csv"
    if raw_file.exists():
        raw_data = analyze_raw_dcs_data(raw_file)
    else:
        print(f"原始数据文件不存在: {raw_file}")
        return
    
    # 寻找CF数据文件
    cf_files = [
        "cf_proxy_demo.csv",
        "cf_proxy.csv", 
        "cf_proxy_infer.csv",
        "cf_econ_sh.csv"
    ]
    
    cf_found = False
    for cf_file in cf_files:
        cf_path = base_dir / cf_file
        if cf_path.exists():
            print(f"\n找到CF数据文件: {cf_file}")
            cf_data, results = analyze_cf_data(cf_path)
            if results:
                generate_recommendations(results)
                cf_found = True
                break
    
    if not cf_found:
        print("\n未找到CF数据文件，建议先运行demo_light.py生成CF数据")
        print("可用命令: python demo_light.py")

if __name__ == "__main__":
    main()
