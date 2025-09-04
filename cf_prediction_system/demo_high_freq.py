#!/usr/bin/env python3
"""
高频数据CF预测系统演示
展示完整的训练和预测流程
"""
import os
import sys
import pandas as pd
import numpy as np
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


def demo_high_freq_system():
    """演示高频数据CF预测系统"""
    
    log_info("🚀 开始高频数据CF预测系统演示...")
    log_info("="*60)
    
    try:
        # 0. 准备输出目录
        output_dir = "demo_results"
        ensure_dir(output_dir)
        log_info(f"输出目录: {output_dir}")
        
        # 1. 数据处理
        log_info("\n📊 步骤1: 数据处理")
        log_info("-" * 30)
        
        processor = DataProcessor()
        
        # 读取完整数据集进行分析
        full_data = pd.read_csv('../xinan_completed_data.csv')
        log_info(f"完整数据集: {full_data.shape[0]}行 × {full_data.shape[1]}列")
        
        # 计算采样频率和时间跨度
        total_samples = full_data.shape[0]
        sampling_rate = 12  # Hz
        total_time_seconds = total_samples / sampling_rate
        total_time_hours = total_time_seconds / 3600
        
        log_info(f"数据时间跨度: {total_time_seconds:.0f}秒 ({total_time_hours:.1f}小时)")
        log_info(f"采样频率: {sampling_rate}Hz (每秒{sampling_rate}个点)")
        
        # 使用全部数据（实际上就是2小时数据）
        raw_data = full_data.copy()
        
        log_info(f"演示数据: {raw_data.shape[0]}行 × {raw_data.shape[1]}列 (全部数据)")
        
        # 预估重采样后的样本数
        expected_resampled = total_samples // (10 * sampling_rate)  # 10秒间隔
        log_info(f"预期重采样后样本数: 约{expected_resampled}个点")
        
        # 预处理数据
        processed_data = processor.process('../xinan_completed_data.csv', 'date')
        log_info(f"处理后数据: {processed_data.shape[0]}行 × {processed_data.shape[1]}列")
        log_info(f"重采样后频率: 0.1Hz (每10秒1个点)")
        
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
        
        # 3. 监督学习训练
        log_info("\n🎯 步骤3: 监督学习模型训练")
        log_info("-" * 30)
        
        supervisor = SupervisedLearner()
        cf_cols = ['CF_econ', 'CF_sh']
        
        # 创建监督学习数据集
        X, y = supervisor.create_supervised_dataset(cf_data, cf_cols)
        log_info(f"训练数据集: {len(X)}样本 × {len(X.columns)}特征 → {len(y.columns)}目标")
        
        # 训练模型
        training_stats = supervisor.train(X, y)
        log_info(f"训练完成: 训练集{training_stats['train_samples']}样本, 测试集{training_stats['test_samples']}样本")
        log_info(f"模型性能: MAE={training_stats['test_metrics']['overall_mae']:.4f}, RMSE={training_stats['test_metrics']['overall_rmse']:.4f}")
        
        # 4. 模型保存
        log_info("\n💾 步骤4: 模型保存")
        log_info("-" * 30)
        
        # 保存CF构造模型
        cf_model_paths = constructor.save_models(output_dir)
        log_info(f"CF模型已保存: {len(cf_model_paths)}个文件")
        
        # 保存监督学习模型
        supervisor_model_path = supervisor.save_model(output_dir)
        log_info(f"监督学习模型已保存: {supervisor_model_path}")
        
        # 5. 预测演示
        log_info("\n🔮 步骤5: CF预测演示")
        log_info("-" * 30)
        
        # 选择预测起始点（使用中间位置）
        start_idx = len(cf_data) // 2
        
        # 进行多步预测
        predictions = supervisor.predict_multi_step(cf_data, cf_cols, start_idx=start_idx)
        log_info(f"预测起始位置: {predictions['start_index']}")
        log_info(f"预测步数: {predictions['horizon']}")
        log_info(f"预测结果形状: {predictions['predictions'].shape}")
        
        # 6. 吹灰检测
        log_info("\n💨 步骤6: 吹灰事件检测")
        log_info("-" * 30)
        
        detector = BlowingDetector()
        blowing_events = detector.detect_blowing_events(cf_data)
        
        if blowing_events and len(blowing_events) > 0:
            log_info(f"检测到{len(blowing_events)}个疑似吹灰事件")
            for i, event in enumerate(blowing_events[:3]):  # 显示前3个事件
                log_info(f"  事件{i+1}: 时间={event.get('start_time', 'N/A')}, 强度={event.get('intensity', 'N/A'):.3f}")
        else:
            log_info("未检测到明显的吹灰事件")
        
        # 7. 可视化
        log_info("\n📈 步骤7: 结果可视化")
        log_info("-" * 30)
        
        visualizer = Visualizer()
        
        try:
            # 训练精度图
            train_plot_path = os.path.join(output_dir, 'training_accuracy.png')
            visualizer.plot_training_accuracy(training_stats, train_plot_path)
            log_info(f"✅ 训练精度图: {train_plot_path}")
            
            # 预测对比图
            pred_plot_path = os.path.join(output_dir, 'prediction_comparison.png')
            visualizer.plot_prediction_comparison(
                actual=cf_data.iloc[start_idx:start_idx+predictions['horizon']][cf_cols].values,
                predicted=predictions['predictions'],
                target_names=cf_cols,
                save_path=pred_plot_path
            )
            log_info(f"✅ 预测对比图: {pred_plot_path}")
            
            # CF时间序列图
            cf_plot_path = os.path.join(output_dir, 'cf_timeseries.png')
            visualizer.plot_cf_timeseries(cf_data, save_path=cf_plot_path)
            log_info(f"✅ CF时间序列图: {cf_plot_path}")
            
        except Exception as e:
            log_error(f"可视化失败: {e}")
        
        # 8. 总结报告
        log_info("\n📋 演示总结报告")
        log_info("="*60)
        log_info(f"✅ 数据处理: {raw_data.shape[0]} → {processed_data.shape[0]}样本 (重采样比例: {processed_data.shape[0]/raw_data.shape[0]:.1%})")
        log_info(f"✅ CF构造: ECON={cf_params.get('econ_success', False)}, SH={cf_params.get('sh_success', False)}")
        log_info(f"✅ 模型训练: MAE={training_stats['test_metrics']['overall_mae']:.4f}")
        log_info(f"✅ 预测能力: {predictions['horizon']}步前瞻 (约{predictions['horizon']*10/60:.1f}分钟)")
        log_info(f"✅ 吹灰检测: {len(blowing_events) if blowing_events else 0}个事件")
        log_info(f"✅ 输出文件: {output_dir}/ 目录")
        
        # 9. 使用建议
        log_info("\n💡 使用建议")
        log_info("-" * 30)
        log_info("1. 对于生产环境，建议使用完整数据集进行训练")
        log_info("2. 根据具体需求调整预测时间窗口（horizon参数）")
        log_info("3. 定期重新训练模型以适应运行状态变化")
        log_info("4. 结合领域专家知识调整吹灰检测阈值")
        log_info("5. 监控模型预测精度，及时发现异常情况")
        
        log_info("\n🎉 高频数据CF预测系统演示完成！")
        return True
        
    except Exception as e:
        log_error(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = demo_high_freq_system()
    if success:
        print("\n" + "="*60)
        print("🎯 演示成功完成！请查看demo_results/目录下的输出文件")
        print("="*60)
    else:
        print("\n❌ 演示失败，请检查错误信息")
