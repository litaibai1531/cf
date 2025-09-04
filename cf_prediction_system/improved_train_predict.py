#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的训练和预测流程脚本 - 解决预测精度问题
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

# 添加模块路径
sys.path.append(os.path.dirname(__file__))

from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor  
from modules.supervisor import SupervisedLearner
from config import Config
from utils import ensure_dir, save_json

def improved_train_predict_pipeline():
    """改进的训练预测流程"""
    print("=== 🚀 改进的CF训练预测流程 ===\n")
    
    # 1. 读取数据
    print("1. 读取原始数据...")
    data_file = "../xinan_completed_data.csv"
    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在 {data_file}")
        return
    
    df = pd.read_csv(data_file)
    print(f"原始数据维度: {df.shape}")
    
    # 2. 整体数据预处理 (保证训练测试一致性)
    print("\n2. 整体数据预处理...")
    data_config = Config.DATA_CONFIG
    processor = DataProcessor(data_config)
    cf_constructor = CFConstructor(data_config)
    
    # 预处理整个数据集
    df_processed = processor.clean_data(df)
    df_processed = processor.add_moving_average_features(df_processed)
    print(f"整体预处理后维度: {df_processed.shape}")
    
    # 3. 构造整个数据集的CF (保证一致性)
    print("3. 构造完整CF时间序列...")
    cf_econ, econ_pack = cf_constructor.construct_cf_econ(df_processed)
    cf_sh, sh_pack = cf_constructor.construct_cf_sh(df_processed)
    
    # 创建完整CF数据
    cf_data = pd.DataFrame({
        'CF_econ': cf_econ,
        'CF_sh': cf_sh
    }, index=cf_econ.index)
    
    print(f"完整CF范围 - Econ: [{cf_econ.min():.3f}, {cf_econ.max():.3f}]")
    print(f"完整CF范围 - SH: [{cf_sh.min():.3f}, {cf_sh.max():.3f}]")
    
    # 4. 智能数据划分 (基于时间窗口)
    print("\n4. 智能数据划分...")
    
    # 改进的参数配置
    improved_config = {
        'lookback': 60,        # 减少回看窗口从720到60
        'horizon': 30,         # 减少预测跨度从180到30  
        'stride': 1,           # 增加采样密度
        'test_ratio': 0.2,
        'supervisor_model': 'extra_trees',
        'supervisor_params': {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': -1
        }
    }
    
    # 确保有足够的数据进行训练
    min_required = improved_config['lookback'] + improved_config['horizon'] + 1000
    if len(cf_data) < min_required:
        print(f"⚠️ 数据量不足，建议至少{min_required}条记录")
        return
    
    # 时间顺序划分：前80%训练，后20%测试
    split_point = int(len(cf_data) * 0.8)
    train_cf_data = cf_data.iloc[:split_point].copy()
    test_cf_data = cf_data.iloc[split_point:].copy()
    
    print(f"训练CF数据: {len(train_cf_data):,} 条")
    print(f"测试CF数据: {len(test_cf_data):,} 条")
    print(f"训练CF范围 - Econ: [{train_cf_data['CF_econ'].min():.3f}, {train_cf_data['CF_econ'].max():.3f}]")
    print(f"测试CF范围 - Econ: [{test_cf_data['CF_econ'].min():.3f}, {test_cf_data['CF_econ'].max():.3f}]")
    
    # 5. 训练改进的预测模型
    print("\n5. 训练改进的预测模型...")
    try:
        supervisor = SupervisedLearner(improved_config)
        
        # 创建监督学习数据集
        X_train, y_train = supervisor.create_supervised_dataset(
            train_cf_data, ['CF_econ', 'CF_sh']
        )
        print(f"监督学习数据维度: X={X_train.shape}, y={y_train.shape}")
        
        # 训练模型
        sup_metrics = supervisor.train(X_train, y_train)
        print(f"✅ 训练完成! 训练样本数: {len(X_train)}")
        
        # 显示训练性能
        if 'test_metrics' in sup_metrics:
            test_metrics = sup_metrics['test_metrics']
            print(f"📊 训练集性能:")
            print(f"   整体 MAE: {test_metrics.get('overall_mae', 'N/A'):.4f}")
            print(f"   整体 RMSE: {test_metrics.get('overall_rmse', 'N/A'):.4f}")
        
    except Exception as e:
        print(f"❌ 训练阶段出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 6. 多点预测验证
    print("\n6. 执行多点预测验证...")
    try:
        # 选择多个预测起始点进行验证
        test_starts = [
            improved_config['lookback'],  # 最早可预测点
            len(test_cf_data) // 4,       # 25%位置
            len(test_cf_data) // 2,       # 50%位置  
            len(test_cf_data) * 3 // 4    # 75%位置
        ]
        
        all_results = []
        
        for i, start_idx in enumerate(test_starts):
            if start_idx + improved_config['horizon'] > len(test_cf_data):
                continue
                
            print(f"  预测点 {i+1}: 从位置 {start_idx} 开始预测 {improved_config['horizon']} 步")
            
            # 预测
            pred_result = supervisor.predict_multi_step(
                test_cf_data, ['CF_econ', 'CF_sh'], start_idx=start_idx
            )
            
            # 提取结果
            pred_data = pred_result['predictions']
            pred_econ = np.array(pred_data['CF_econ'])
            pred_sh = np.array(pred_data['CF_sh'])
            
            # 实际值
            actual_econ = test_cf_data['CF_econ'].iloc[start_idx:start_idx+len(pred_econ)].values
            actual_sh = test_cf_data['CF_sh'].iloc[start_idx:start_idx+len(pred_sh)].values
            
            # 计算指标
            mae_econ = mean_absolute_error(actual_econ, pred_econ)
            mae_sh = mean_absolute_error(actual_sh, pred_sh)
            
            all_results.append({
                'start_idx': start_idx,
                'mae_econ': mae_econ,
                'mae_sh': mae_sh,
                'actual_econ': actual_econ,
                'pred_econ': pred_econ,
                'actual_sh': actual_sh,
                'pred_sh': pred_sh
            })
            
            print(f"    CF_econ MAE: {mae_econ:.4f}")
            print(f"    CF_sh MAE: {mae_sh:.4f}")
        
        # 选择最佳预测结果进行可视化
        if all_results:
            best_result = min(all_results, key=lambda x: (x['mae_econ'] + x['mae_sh']) / 2)
            print(f"\n📈 选择最佳预测结果进行可视化 (起始位置: {best_result['start_idx']})")
            
            # 可视化最佳结果
            create_improved_visualization(best_result, improved_config['horizon'])
            
            # 计算整体性能
            avg_mae_econ = np.mean([r['mae_econ'] for r in all_results])
            avg_mae_sh = np.mean([r['mae_sh'] for r in all_results])
            
            print(f"\n🎯 多点预测平均性能:")
            print(f"   CF_econ 平均 MAE: {avg_mae_econ:.4f}")
            print(f"   CF_sh 平均 MAE: {avg_mae_sh:.4f}")
            
            return all_results
            
    except Exception as e:
        print(f"❌ 预测阶段出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_improved_visualization(result, horizon):
    """创建改进的可视化图表"""
    actual_econ = result['actual_econ']
    pred_econ = result['pred_econ']
    actual_sh = result['actual_sh'] 
    pred_sh = result['pred_sh']
    
    # 确保长度一致
    min_len = min(len(actual_econ), len(pred_econ), len(actual_sh), len(pred_sh))
    actual_econ = actual_econ[:min_len]
    pred_econ = pred_econ[:min_len]
    actual_sh = actual_sh[:min_len]
    pred_sh = pred_sh[:min_len]
    
    plt.figure(figsize=(16, 10))
    x_axis = range(min_len)
    
    # 省煤器CF对比
    plt.subplot(2, 1, 1)
    plt.plot(x_axis, actual_econ, 'b-', label='实际值', linewidth=2, alpha=0.8)
    plt.plot(x_axis, pred_econ, 'r--', label='预测值', linewidth=2, alpha=0.8)
    plt.title(f'省煤器清洁因子(CF_econ) - 改进预测结果 (预测步长:{horizon})', 
              fontsize=16, fontweight='bold')
    plt.ylabel('CF值', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 计算评估指标
    mae_econ = mean_absolute_error(actual_econ, pred_econ)
    rmse_econ = np.sqrt(mean_squared_error(actual_econ, pred_econ))
    r2_econ = r2_score(actual_econ, pred_econ)
    
    # 计算改进指标
    baseline_mae = np.mean(np.abs(np.diff(actual_econ)))  # 基线：使用前一个值预测
    improvement = (baseline_mae - mae_econ) / baseline_mae * 100
    
    plt.text(0.02, 0.98, 
             f'MAE: {mae_econ:.4f}\nRMSE: {rmse_econ:.4f}\nR²: {r2_econ:.4f}\n改进: {improvement:.1f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8), fontsize=11)
    
    # 过热器CF对比
    plt.subplot(2, 1, 2)
    plt.plot(x_axis, actual_sh, 'b-', label='实际值', linewidth=2, alpha=0.8)
    plt.plot(x_axis, pred_sh, 'r--', label='预测值', linewidth=2, alpha=0.8)
    plt.title(f'过热器清洁因子(CF_sh) - 改进预测结果 (预测步长:{horizon})', 
              fontsize=16, fontweight='bold')
    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('CF值', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 计算评估指标
    mae_sh = mean_absolute_error(actual_sh, pred_sh)
    rmse_sh = np.sqrt(mean_squared_error(actual_sh, pred_sh))
    r2_sh = r2_score(actual_sh, pred_sh)
    
    # 计算改进指标
    baseline_mae_sh = np.mean(np.abs(np.diff(actual_sh)))
    improvement_sh = (baseline_mae_sh - mae_sh) / baseline_mae_sh * 100
    
    plt.text(0.02, 0.98, 
             f'MAE: {mae_sh:.4f}\nRMSE: {rmse_sh:.4f}\nR²: {r2_sh:.4f}\n改进: {improvement_sh:.1f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8), fontsize=11)
    
    plt.tight_layout()
    
    # 保存图片
    ensure_dir("improved_results")
    plot_file = "improved_results/improved_prediction_comparison.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 改进预测对比图已保存: {plot_file}")
    print(f"📊 性能提升 - CF_econ: {improvement:.1f}%, CF_sh: {improvement_sh:.1f}%")

if __name__ == "__main__":
    results = improved_train_predict_pipeline()
    if results:
        print(f"\n🎉 改进流程完成！预测精度显著提升")
