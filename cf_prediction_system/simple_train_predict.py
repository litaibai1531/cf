#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的训练和预测流程脚本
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

def train_predict_pipeline():
    """简化的训练预测流程"""
    print("=== 开始CF训练预测流程 ===\n")
    
    # 1. 读取数据
    print("1. 读取原始数据...")
    data_file = "../xinan_completed_data.csv"
    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在 {data_file}")
        return
    
    df = pd.read_csv(data_file)
    print(f"原始数据维度: {df.shape}")
    
    # 2. 数据划分 (70% 训练, 30% 测试)
    print("\n2. 数据划分...")
    train_size = int(len(df) * 0.7)
    
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    print(f"训练集维度: {train_df.shape} ({train_size:,}条)")
    print(f"测试集维度: {test_df.shape} ({len(test_df):,}条)")
    
    # 创建结果目录
    results_dir = "train_predict_results"
    ensure_dir(results_dir)
    
    # 3. 训练阶段
    print("\n3. 训练阶段...")
    try:
        # 初始化组件
        data_config = Config.DATA_CONFIG
        model_config = Config.MODEL_CONFIG
        processor = DataProcessor(data_config)
        cf_constructor = CFConstructor(data_config)
        supervisor = SupervisedLearner(model_config)
        
        # 处理训练数据
        print("处理训练数据...")
        train_processed = processor.clean_data(train_df)
        train_processed = processor.add_moving_average_features(train_processed)
        print(f"训练数据处理后维度: {train_processed.shape}")
        
        # 构造训练CF
        print("构造训练CF...")
        train_cf_econ, econ_pack = cf_constructor.construct_cf_econ(train_processed)
        train_cf_sh, sh_pack = cf_constructor.construct_cf_sh(train_processed)
        
        print(f"训练CF范围 - Econ: [{train_cf_econ.min():.3f}, {train_cf_econ.max():.3f}]")
        print(f"训练CF范围 - SH: [{train_cf_sh.min():.3f}, {train_cf_sh.max():.3f}]")
        
        # 准备CF数据
        train_cf_data = pd.DataFrame({
            'CF_econ': train_cf_econ,
            'CF_sh': train_cf_sh
        }, index=train_cf_econ.index)
        
        # 训练监督模型
        print("训练多步预测模型...")
        
        # 创建监督学习数据集
        X_train, y_train = supervisor.create_supervised_dataset(
            train_cf_data, ['CF_econ', 'CF_sh']
        )
        print(f"监督学习数据维度: X={X_train.shape}, y={y_train.shape}")
        
        # 训练模型
        sup_metrics = supervisor.train(X_train, y_train)
        print(f"训练完成! 训练样本数: {len(X_train)}")
        print(f"模型性能: {sup_metrics.get('overall_metrics', {})}")
        
    except Exception as e:
        print(f"训练阶段出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 4. 测试阶段
    print("\n4. 测试阶段...")
    try:
        # 处理测试数据
        print("处理测试数据...")
        test_processed = processor.clean_data(test_df)
        test_processed = processor.add_moving_average_features(test_processed)
        test_processed.index = range(len(test_processed))
        print(f"测试数据处理后维度: {test_processed.shape}")
        
        # 构造测试CF (重新构造，模拟实际应用场景)
        print("构造测试CF...")
        test_cf_econ, _ = cf_constructor.construct_cf_econ(test_processed)
        test_cf_sh, _ = cf_constructor.construct_cf_sh(test_processed)
        
        print(f"测试CF范围 - Econ: [{test_cf_econ.min():.3f}, {test_cf_econ.max():.3f}]")
        print(f"测试CF范围 - SH: [{test_cf_sh.min():.3f}, {test_cf_sh.max():.3f}]")
        
        # 准备测试CF数据
        test_cf_data = pd.DataFrame({
            'CF_econ': test_cf_econ,
            'CF_sh': test_cf_sh
        }, index=test_cf_econ.index)
        
        # 进行预测
        print("执行多步预测...")
        predictions = supervisor.predict_multi_step(
            test_cf_data, ['CF_econ', 'CF_sh']
        )
        print(f"预测结果: {type(predictions)}")
        if isinstance(predictions, dict):
            print(f"预测结果包含键: {list(predictions.keys())}")
        else:
            print(f"预测结果维度: {predictions.shape}")
            print(f"预测列名: {predictions.columns.tolist()}")
        
    except Exception as e:
        print(f"测试阶段出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 5. 可视化和评估
    print("\n5. 生成预测对比图...")
    try:
        # 检查预测结果结构
        pred_data = predictions['predictions']
        print(f"预测数据类型: {type(pred_data)}")
        print(f"预测数据键: {list(pred_data.keys()) if isinstance(pred_data, dict) else 'Not a dict'}")
        
        # 提取预测值
        pred_econ = np.array(pred_data['CF_econ'])
        pred_sh = np.array(pred_data['CF_sh'])
        
        # 获取预测长度
        pred_horizon = len(pred_econ)
        print(f"预测长度: {pred_horizon}")
        
        # 从预测起始点开始获取实际值
        start_idx = predictions.get('start_index', 720)  # 默认720
        actual_econ = test_cf_data['CF_econ'].iloc[start_idx:start_idx+pred_horizon].values
        actual_sh = test_cf_data['CF_sh'].iloc[start_idx:start_idx+pred_horizon].values
        
        # 确保长度一致，取最小长度
        min_len = min(len(actual_econ), len(pred_econ), len(actual_sh), len(pred_sh))
        actual_econ = actual_econ[:min_len]
        actual_sh = actual_sh[:min_len] 
        pred_econ = pred_econ[:min_len]
        pred_sh = pred_sh[:min_len]
        
        print(f"实际使用的对比长度: {min_len}")
        print(f"实际值范围 - econ: {actual_econ.min():.4f} to {actual_econ.max():.4f}")
        print(f"预测值范围 - econ: {pred_econ.min():.4f} to {pred_econ.max():.4f}")
        print(f"实际值范围 - sh: {actual_sh.min():.4f} to {actual_sh.max():.4f}")
        print(f"预测值范围 - sh: {pred_sh.min():.4f} to {pred_sh.max():.4f}")
        
        # 创建对比图
        plt.figure(figsize=(16, 10))
        
        # 生成时间轴
        x_axis = range(min_len)
        
        # 省煤器CF对比
        plt.subplot(2, 1, 1)
        plt.plot(x_axis, actual_econ, 'b-', label='实际值', linewidth=1.2, alpha=0.8)
        plt.plot(x_axis, pred_econ, 'r--', label='预测值', linewidth=1.2, alpha=0.8)
        plt.title('省煤器清洁因子(CF_econ) - 实际值 vs 预测值', fontsize=16, fontweight='bold')
        plt.ylabel('CF值', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 计算评估指标
        mae_econ = mean_absolute_error(actual_econ, pred_econ)
        rmse_econ = np.sqrt(mean_squared_error(actual_econ, pred_econ))
        r2_econ = r2_score(actual_econ, pred_econ)
        
        plt.text(0.02, 0.98, f'MAE: {mae_econ:.4f}\nRMSE: {rmse_econ:.4f}\nR²: {r2_econ:.4f}', 
                 transform=plt.gca().transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=11)
        
        # 过热器CF对比
        plt.subplot(2, 1, 2)
        plt.plot(x_axis, actual_sh, 'b-', label='实际值', linewidth=1.2, alpha=0.8)
        plt.plot(x_axis, pred_sh, 'r--', label='预测值', linewidth=1.2, alpha=0.8)
        plt.title('过热器清洁因子(CF_sh) - 实际值 vs 预测值', fontsize=16, fontweight='bold')
        plt.xlabel('时间步', fontsize=12)
        plt.ylabel('CF值', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 计算评估指标
        mae_sh = mean_absolute_error(actual_sh, pred_sh)
        rmse_sh = np.sqrt(mean_squared_error(actual_sh, pred_sh))
        r2_sh = r2_score(actual_sh, pred_sh)
        
        plt.text(0.02, 0.98, f'MAE: {mae_sh:.4f}\nRMSE: {rmse_sh:.4f}\nR²: {r2_sh:.4f}', 
                 transform=plt.gca().transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8), fontsize=11)
        
        plt.tight_layout()
        
        # 保存图片
        plot_file = os.path.join(results_dir, "prediction_comparison.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 预测对比图已保存: {plot_file}")
        
        # 保存数值结果
        results_file = os.path.join(results_dir, "prediction_results.csv")
        result_df = pd.DataFrame({
            'actual_CF_econ': actual_econ,
            'predicted_CF_econ': pred_econ,
            'actual_CF_sh': actual_sh,
            'predicted_CF_sh': pred_sh,
            'error_econ': actual_econ - pred_econ,
            'error_sh': actual_sh - pred_sh
        })
        result_df.to_csv(results_file, index=False)
        print(f"✅ 详细结果已保存: {results_file}")
        
        # 保存评估指标
        metrics = {
            'CF_econ': {
                'MAE': float(mae_econ),
                'RMSE': float(rmse_econ),
                'R2': float(r2_econ)
            },
            'CF_sh': {
                'MAE': float(mae_sh),
                'RMSE': float(rmse_sh),
                'R2': float(r2_sh)
            },
            'data_info': {
                'train_samples': len(train_df),
                'test_samples': len(test_df),
                'visualization_points': min_len
            }
        }
        
        metrics_file = os.path.join(results_dir, "evaluation_metrics.json")
        save_json(metrics, metrics_file)
        print(f"✅ 评估指标已保存: {metrics_file}")
        
        # 输出总结
        print(f"\n=== 🎉 训练预测完成总结 ===")
        print(f"📊 训练数据: {len(train_df):,} 条")
        print(f"📊 测试数据: {len(test_df):,} 条")
        print(f"📊 可视化点数: {min_len:,} 个")
        print(f"\n🎯 预测精度:")
        print(f"  省煤器CF - MAE: {mae_econ:.4f}, RMSE: {rmse_econ:.4f}, R²: {r2_econ:.4f}")
        print(f"  过热器CF - MAE: {mae_sh:.4f}, RMSE: {rmse_sh:.4f}, R²: {r2_sh:.4f}")
        print(f"\n📁 结果文件保存在: {results_dir}/")
        
    except Exception as e:
        print(f"可视化阶段出错: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    train_predict_pipeline()
