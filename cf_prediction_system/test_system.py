#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CF预测系统测试脚本
"""
import os
import sys
import pandas as pd

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import log_info, log_error
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import SupervisedLearner
from modules.visualization import Visualizer

def test_system():
    """测试整个系统"""
    
    # 数据文件路径
    data_path = "../xinan_completed_data.csv"
    
    if not os.path.exists(data_path):
        log_error(f"Data file not found: {data_path}")
        return False
    
    log_info("开始测试CF预测系统...")
    
    try:
        # 1. 测试数据预处理
        log_info("1. 测试数据预处理...")
        data_processor = DataProcessor()
        df = data_processor.process(
            file_path=data_path,
            time_col='date',
            downsample=None
        )
        log_info(f"   数据处理完成，形状: {df.shape}")
        
        # 2. 测试CF构造
        log_info("2. 测试CF构造...")
        cf_constructor = CFConstructor()
        
        # 只使用部分数据进行快速测试
        test_df = df.iloc[:5000].copy()
        cf_df, cf_results = cf_constructor.construct_both_cf(test_df)
        
        log_info(f"   CF构造完成，ECON成功: {cf_results['econ_success']}, SH成功: {cf_results['sh_success']}")
        
        # 3. 测试监督学习
        log_info("3. 测试监督学习...")
        supervisor = SupervisedLearner()
        
        # 使用较小的参数进行快速测试
        supervisor.lookback = 60
        supervisor.horizon = 15
        supervisor.stride = 5
        
        # 合并数据和CF
        combined_df = test_df.join(cf_df, how='inner')
        cf_cols = [col for col in ['CF_econ', 'CF_sh'] if col in cf_df.columns]
        
        X, y = supervisor.create_supervised_dataset(combined_df, cf_cols)
        log_info(f"   监督学习数据集创建完成，样本数: {len(X)}")
        
        if len(X) > 0:
            training_stats = supervisor.train(X, y)
            log_info(f"   模型训练完成，训练样本: {training_stats['train_samples']}")
            
            # 4. 测试预测
            log_info("4. 测试预测...")
            predictions = supervisor.predict(X.iloc[:10])
            log_info(f"   预测完成，预测形状: {predictions.shape}")
            
            # 5. 测试可视化
            log_info("5. 测试可视化...")
            visualizer = Visualizer()
            
            # 获取MAE曲线
            mae_curves = supervisor.get_step_mae_curves()
            
            # 绘制训练精度图（不保存）
            visualizer.plot_training_accuracy(mae_curves, save_path=None)
            
            # 绘制CF时间序列图（不保存）
            visualizer.plot_cf_time_series(cf_df, time_col='date', save_path=None)
            
            log_info("   可视化测试完成")
        
        log_info("✅ 系统测试成功完成！")
        return True
        
    except Exception as e:
        log_error(f"❌ 系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_system()
    if success:
        print("\n🎉 CF预测系统测试通过！可以开始正式使用。")
        print("\n使用示例:")
        print("python train.py --data_path ../xinan_completed_data.csv --add_m60 --detect_blowing")
    else:
        print("\n❌ 系统测试失败，请检查错误信息。")
