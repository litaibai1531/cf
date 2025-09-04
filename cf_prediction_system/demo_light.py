#!/usr/bin/env python3
"""
轻量级CF预测系统演示
内存优化版本，适合普通PC运行
"""
import os
import sys
import pandas as pd
import numpy as np
import gc
from datetime import datetime

# 添加模块路径
sys.path.append('.')

from config import Config
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import SupervisedLearner
from modules.visualization import Visualizer
from modules.blowing_detector import BlowingDetector
from utils import log_info, log_error, ensure_dir


def demo_light_cf_system():
    """轻量级CF预测系统演示"""
    
    log_info("🚀 开始轻量级CF预测系统演示...")
    log_info("="*60)
    
    try:
        # 0. 准备输出目录
        output_dir = "demo_light_results"
        ensure_dir(output_dir)
        log_info(f"输出目录: {output_dir}")
        
        # 1. 数据处理（使用较小的数据集）
        log_info("\n📊 步骤1: 数据处理")
        log_info("-" * 30)
        
        processor = DataProcessor()
        
        # 使用5000行数据进行演示（约7分钟的12Hz数据）
        log_info("加载演示数据...")
        raw_data = pd.read_csv('../xinan_completed_data.csv').head(5000)
        log_info(f"演示数据: {raw_data.shape[0]}行 × {raw_data.shape[1]}列")
        log_info(f"数据时长: 约{raw_data.shape[0]/12/60:.1f}分钟")
        
        # 手动处理数据步骤以节省内存
        log_info("开始数据处理...")
        
        # 1. 时间列处理
        if 'date' in raw_data.columns:
            try:
                raw_data['date'] = pd.to_datetime(raw_data['date'])
                log_info("时间列处理完成")
            except:
                log_info("时间列处理跳过")
        
        # 2. 数据清洗
        processed_data = processor.clean_data(raw_data)
        log_info(f"数据清洗完成: {processed_data.shape}")
        
        # 3. 处理缺失值
        processed_data = processor.handle_missing_values(processed_data, 'median')
        log_info(f"缺失值处理完成")
        
        # 4. 重采样
        processed_data = processor.resample_data(processed_data, 'date', '10S')
        log_info(f"重采样完成: {processed_data.shape}")
        
        # 5. 添加移动平均特征
        processed_data = processor.add_moving_average_features(processed_data, window=60)
        log_info(f"特征工程完成: {processed_data.shape}")
        
        log_info(f"处理后数据: {processed_data.shape[0]}行 × {processed_data.shape[1]}列")
        
        # 释放原始数据内存
        del raw_data
        gc.collect()
        
        # 2. CF构造
        log_info("\n🔧 步骤2: 清洁因子构造")
        log_info("-" * 30)
        
        constructor = CFConstructor()
        cf_data, cf_params = constructor.construct_both_cf(processed_data)
        
        log_info(f"CF_econ统计: mean={cf_data['CF_econ'].mean():.4f}, std={cf_data['CF_econ'].std():.4f}")
        log_info(f"CF_sh统计: mean={cf_data['CF_sh'].mean():.4f}, std={cf_data['CF_sh'].std():.4f}")
        
        # 保存CF数据
        cf_file = os.path.join(output_dir, 'cf_data.csv')
        cf_data.to_csv(cf_file, index=False)
        log_info(f"CF数据已保存: {cf_file}")
        
        # 释放处理数据内存
        del processed_data
        gc.collect()
        
        # 3. 轻量级监督学习训练
        log_info("\n🎯 步骤3: 轻量级监督学习模型训练")
        log_info("-" * 30)
        
        # 创建轻量级监督学习器（减少参数）
        light_config = {
            'lookback': 60,      # 减少到60步 (10分钟历史)
            'horizon': 30,       # 减少到30步 (5分钟预测)
            'stride': 10,        # 增加stride减少样本数
            'n_estimators': 20,  # 减少树的数量
            'max_depth': 5,      # 限制树深度
            'n_jobs': 1          # 单线程运行
        }
        
        supervisor = SupervisedLearner(config=light_config)
        cf_cols = ['CF_econ', 'CF_sh']
        
        # 只使用部分数据进行训练（最后1000行）
        train_data = cf_data.tail(1000).copy()
        
        # 创建监督学习数据集
        X, y = supervisor.create_supervised_dataset(train_data, cf_cols)
        log_info(f"训练数据集: {len(X)}样本 × {len(X.columns)}特征 → {len(y.columns)}目标")
        
        if len(X) > 50:  # 确保有足够样本
            # 训练模型
            training_stats = supervisor.train(X, y)
            log_info(f"训练完成: 训练集{training_stats['train_samples']}样本, 测试集{training_stats['test_samples']}样本")
            log_info(f"模型性能: MAE={training_stats['test_metrics']['overall_mae']:.4f}")
            
            # 4. 预测演示
            log_info("\n🔮 步骤4: CF预测演示")
            log_info("-" * 30)
            
            # 选择预测起始点
            start_idx = len(train_data) // 2
            
            # 进行预测
            predictions = supervisor.predict_multi_step(train_data, cf_cols, start_idx=start_idx)
            log_info(f"预测起始位置: {predictions['start_index']}")
            log_info(f"预测步数: {predictions['horizon']}")
            
            # 5. 简化的可视化
            log_info("\n📈 步骤5: 结果可视化")
            log_info("-" * 30)
            
            visualizer = Visualizer()
            
            try:
                # 训练精度图
                train_plot_path = os.path.join(output_dir, 'training_accuracy.png')
                visualizer.plot_training_accuracy(training_stats, train_plot_path)
                log_info(f"✅ 训练精度图: {train_plot_path}")
                
                # 预测对比图
                pred_plot_path = os.path.join(output_dir, 'prediction_comparison.png')
                actual_data = train_data.iloc[start_idx:start_idx+predictions['horizon']][cf_cols].values
                visualizer.plot_prediction_comparison(
                    actual=actual_data,
                    predicted=predictions['predictions'],
                    target_names=cf_cols,
                    save_path=pred_plot_path
                )
                log_info(f"✅ 预测对比图: {pred_plot_path}")
                
            except Exception as e:
                log_error(f"可视化失败: {e}")
            
            # 6. 总结报告
            log_info("\n📋 轻量级演示总结")
            log_info("="*60)
            log_info(f"✅ 数据规模: {cf_data.shape[0]}个重采样点")
            log_info(f"✅ CF构造: ECON={cf_params.get('econ_success', False)}, SH={cf_params.get('sh_success', False)}")
            log_info(f"✅ 模型训练: MAE={training_stats['test_metrics']['overall_mae']:.4f}")
            log_info(f"✅ 预测能力: {predictions['horizon']}步前瞻 (约{predictions['horizon']*10/60:.1f}分钟)")
            log_info(f"✅ 内存友好: 轻量级参数配置")
            
            # 7. 内存优化建议
            log_info("\n💡 内存优化建议")
            log_info("-" * 30)
            log_info("1. 分批处理大数据集，避免一次加载全部数据")
            log_info("2. 减少lookback和horizon参数降低特征维度") 
            log_info("3. 使用stride跳跃采样减少训练样本数")
            log_info("4. 限制模型复杂度（树的数量和深度）")
            log_info("5. 及时删除不需要的变量并调用gc.collect()")
            
            log_info("\n🎉 轻量级CF预测系统演示完成！")
            return True
            
        else:
            log_error("训练样本数不足")
            return False
            
    except Exception as e:
        log_error(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 清理内存
        gc.collect()


if __name__ == "__main__":
    success = demo_light_cf_system()
    if success:
        print("\n" + "="*60)
        print("🎯 轻量级演示成功完成！请查看demo_light_results/目录")
        print("="*60)
    else:
        print("\n❌ 演示失败，请检查错误信息")
