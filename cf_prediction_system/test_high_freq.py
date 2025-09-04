#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CF预测系统高频数据测试脚本
针对12Hz采样数据进行优化测试
"""
import os
import sys
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import log_info, log_error
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import SupervisedLearner
from modules.visualization import Visualizer

def test_high_freq_system():
    """测试高频采样CF预测系统"""
    try:
        log_info("开始测试高频CF预测系统...")
        log_info(f"采样频率: 12Hz (每秒12个点)")
        log_info(f"推荐配置: lookback={Config.MODEL_CONFIG['lookback']}, horizon={Config.MODEL_CONFIG['horizon']}")
        
        # 1. 测试数据预处理（使用重采样降低数据量）
        log_info("1. 测试数据预处理（包含重采样）...")
        processor = DataProcessor()
        
        # 使用较小的数据集进行测试
        df = processor.load_data('../xinan_completed_data.csv', 'date')
        log_info(f"   原始数据形状: {df.shape}")
        
        # 只使用前10000个样本进行快速测试
        test_df = df.head(10000).copy()
        log_info(f"   测试数据形状: {test_df.shape}")
        
        # 执行重采样和预处理
        processed_df = processor.process(
            file_path='../xinan_completed_data.csv',
            time_col='date',
            downsample='10S'  # 降采样到10秒间隔
        )
        processed_df = processed_df.head(1000)  # 进一步缩小数据集
        log_info(f"   处理后数据形状: {processed_df.shape}")
        
        # 2. 测试CF构造
        log_info("2. 测试CF构造...")
        cf_constructor = CFConstructor()
        
        # 使用更小的数据集构造CF
        cf_df, cf_results = cf_constructor.construct_both_cf(processed_df.head(500))
        log_info(f"   CF构造完成，ECON成功: {cf_results['econ_success']}, SH成功: {cf_results['sh_success']}")
        
        if cf_results['econ_success']:
            cf_econ_stats = cf_results['econ_params']['cf_params']
            log_info(f"   CF_econ统计: mean={cf_econ_stats['cf_mean']:.3f}, std={cf_econ_stats['cf_std']:.3f}")
        
        if cf_results['sh_success']:
            cf_sh_stats = cf_results['sh_params']['cf_params']
            log_info(f"   CF_sh统计: mean={cf_sh_stats['cf_mean']:.3f}, std={cf_sh_stats['cf_std']:.3f}")
        
        # 3. 测试监督学习（使用更小的参数）
        log_info("3. 测试监督学习...")
        supervisor = SupervisedLearner()
        
        # 调整参数适应小数据集
        supervisor.lookback = 30   # 减小历史窗口
        supervisor.horizon = 10    # 减小预测步长
        supervisor.stride = 3      # 减小采样步长
        
        # 合并数据和CF
        combined_df = processed_df.head(500).join(cf_df, how='inner')
        cf_cols = [col for col in ['CF_econ', 'CF_sh'] if col in cf_df.columns and cf_df[col].notnull().any()]
        
        if cf_cols:
            X, y = supervisor.create_supervised_dataset(combined_df, cf_cols)
            log_info(f"   监督学习数据集: {len(X)}样本, {len(X.columns)}特征, {len(y.columns)}目标")
            
            if len(X) > 10:  # 确保有足够的样本
                training_stats = supervisor.train(X, y)
                log_info(f"   模型训练完成: 训练{training_stats['train_samples']}样本, 测试{training_stats['test_samples']}样本")
                log_info(f"   测试MAE: {training_stats['test_metrics']['overall_mae']:.4f}")
                
                # 4. 测试预测
                log_info("4. 测试预测...")
                sample_predictions = supervisor.predict_multi_step(
                    combined_df, cf_cols, start_idx=supervisor.lookback
                )
                log_info(f"   预测完成: 起始位置={sample_predictions['start_index']}, 预测步数={sample_predictions['horizon']}")
                
                # 5. 测试可视化
                log_info("5. 测试可视化...")
                visualizer = Visualizer()
                
                # 创建训练精度图
                try:
                    save_path = os.path.join('.', 'test_train_accuracy.png')
                    train_plot = visualizer.plot_training_accuracy(training_stats, save_path)
                    log_info(f"   训练精度图已保存: {train_plot}")
                except Exception as e:
                    log_error(f"   可视化失败: {e}")
                
                log_info("✅ 高频数据系统测试成功！")
                
                # 输出总结
                log_info("="*50)
                log_info("测试总结:")
                log_info(f"- 原始数据: 86400样本 (12Hz采样)")
                log_info(f"- 重采样后: {processed_df.shape[0]}样本 (10秒间隔)")
                log_info(f"- CF构造: ECON={cf_results['econ_success']}, SH={cf_results['sh_success']}")
                log_info(f"- 监督学习: {len(X)}样本, MAE={training_stats['test_metrics']['overall_mae']:.4f}")
                log_info(f"- 预测能力: {sample_predictions['horizon']}步前瞻")
                log_info("="*50)
                
                return True
            else:
                log_error("监督学习样本数不足")
        else:
            log_error("没有可用的CF列")
            
    except Exception as e:
        log_error(f"❌ 高频数据系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_demo_training_command():
    """创建适合高频数据的演示训练命令"""
    log_info("\n推荐的训练命令（适合高频数据）:")
    cmd = """python train.py \\
    --data_file ../xinan_completed_data.csv \\
    --output_dir ./results \\
    --time_col date \\
    --downsample 10S \\
    --lookback 360 \\
    --horizon 120 \\
    --stride 6 \\
    --n_estimators 100 \\
    --add_m60 \\
    --detect_blowing"""
    print(cmd)
    
    log_info("\n参数说明:")
    log_info("- downsample 10S: 将12Hz数据降采样到0.1Hz (10秒间隔)")
    log_info("- lookback 360: 历史窗口60分钟 (360*10s = 3600s = 1小时)")
    log_info("- horizon 120: 预测窗口20分钟 (120*10s = 1200s = 20分钟)")
    log_info("- stride 6: 每60秒生成一个训练样本")

if __name__ == '__main__':
    success = test_high_freq_system()
    if success:
        create_demo_training_command()
    else:
        log_error("测试失败，请检查错误信息")
