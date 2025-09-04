#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CF预测系统：数据划分、训练和预测
实现训练/测试数据划分，并生成实际值vs预测值对比图
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import joblib
from pathlib import Path

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from config import Config
from utils import log_info, log_error, ensure_dir, save_json
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import CFSupervisor

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

class CFTrainPredict:
    """CF训练预测系统"""
    
    def __init__(self, config_path=None):
        self.config = Config(config_path)
        setup_logging(self.config.get('log_level', 'INFO'))
        self.results_dir = Path("train_predict_results")
        self.results_dir.mkdir(exist_ok=True)
        
    def split_data(self, data_file, train_ratio=0.7):
        """划分训练和测试数据"""
        log_info(f"Loading data from {data_file}")
        df = pd.read_csv(data_file)
        
        # 计算划分点
        total_size = len(df)
        train_size = int(total_size * train_ratio)
        
        # 按时间顺序划分（前70%训练，后30%测试）
        train_df = df.iloc[:train_size].copy()
        test_df = df.iloc[train_size:].copy()
        
        log_info(f"原始数据: {total_size}条")
        log_info(f"训练数据: {len(train_df)}条 ({train_ratio*100:.1f}%)")
        log_info(f"测试数据: {len(test_df)}条 ({(1-train_ratio)*100:.1f}%)")
        
        # 保存划分后的数据
        train_file = self.results_dir / "train_data.csv"
        test_file = self.results_dir / "test_data.csv"
        
        train_df.to_csv(train_file, index=False)
        test_df.to_csv(test_file, index=False)
        
        log_info(f"训练数据保存至: {train_file}")
        log_info(f"测试数据保存至: {test_file}")
        
        return train_file, test_file, train_df, test_df
    
    def train_model(self, train_file):
        """训练CF预测模型"""
        log_info("开始训练CF预测模型...")
        
        # 数据处理
        processor = DataProcessor(self.config)
        train_df = processor.load_data(str(train_file))
        train_df = processor.clean_data(train_df)
        
        # CF构造
        cf_constructor = CFConstructor(self.config)
        
        # 构造CF_econ
        cf_econ, cf_econ_params = cf_constructor.construct_cf_econ(train_df)
        log_info(f"CF_econ构造完成: {len(cf_econ)}个数据点")
        
        # 构造CF_sh  
        cf_sh, cf_sh_params = cf_constructor.construct_cf_sh(train_df)
        log_info(f"CF_sh构造完成: {len(cf_sh)}个数据点")
        
        # 准备监督学习数据
        supervisor = CFSupervisor(self.config)
        
        # 创建CF数据框
        cf_df = pd.DataFrame({
            'CF_econ': cf_econ,
            'CF_sh': cf_sh
        }, index=cf_econ.index)
        
        # 构造监督学习样本
        X, y, feature_names, sample_indices = supervisor.create_supervised_samples(
            cf_df, train_df
        )
        
        log_info(f"监督学习样本: X{X.shape}, y{y.shape}")
        
        # 训练模型
        model, metrics = supervisor.train_model(X, y, feature_names)
        
        # 保存模型和相关信息
        model_info = {
            'model': model,
            'feature_names': feature_names,
            'cf_econ_params': cf_econ_params,
            'cf_sh_params': cf_sh_params,
            'econ_constructor': cf_constructor,  # 保存构造器以便测试时使用
            'sh_constructor': cf_constructor,
            'config': self.config,
            'metrics': metrics
        }
        
        model_file = self.results_dir / "cf_prediction_model.joblib"
        joblib.dump(model_info, model_file)
        log_info(f"模型保存至: {model_file}")
        
        # 生成训练精度图
        self.plot_training_accuracy(metrics)
        
        return model_info
    
    def predict_and_evaluate(self, model_info, test_file):
        """预测并评估模型性能"""
        log_info("开始预测测试数据...")
        
        # 加载测试数据
        processor = DataProcessor(self.config)
        test_df = processor.load_data(str(test_file))
        test_df = processor.clean_data(test_df)
        
        # 使用训练好的CF构造器生成测试集CF
        cf_constructor = model_info['econ_constructor']
        
        # 构造测试集CF（使用训练时的参数）
        cf_econ_test, _ = cf_constructor.construct_cf_econ(test_df)
        cf_sh_test, _ = cf_constructor.construct_cf_sh(test_df)
        
        log_info(f"测试集CF构造完成: CF_econ {len(cf_econ_test)}, CF_sh {len(cf_sh_test)}")
        
        # 创建测试CF数据框
        cf_test_df = pd.DataFrame({
            'CF_econ': cf_econ_test,
            'CF_sh': cf_sh_test
        }, index=cf_econ_test.index)
        
        # 构造测试监督学习样本
        supervisor = CFSupervisor(self.config)
        X_test, y_test, _, test_sample_indices = supervisor.create_supervised_samples(
            cf_test_df, test_df
        )
        
        log_info(f"测试监督学习样本: X{X_test.shape}, y{y_test.shape}")
        
        # 预测
        model = model_info['model']
        y_pred = model.predict(X_test)
        
        # 计算预测精度
        from utils import calculate_metrics
        
        # 分别计算CF_econ和CF_sh的精度
        horizon = self.config.get('horizon', 30)
        
        metrics_econ = {}
        metrics_sh = {}
        
        for h in range(horizon):
            # CF_econ (前半部分)
            econ_true = y_test[:, h]
            econ_pred = y_pred[:, h]
            metrics_econ[f'step_{h+1}'] = calculate_metrics(econ_true, econ_pred)
            
            # CF_sh (后半部分)
            sh_true = y_test[:, horizon + h]
            sh_pred = y_pred[:, horizon + h]
            metrics_sh[f'step_{h+1}'] = calculate_metrics(sh_true, sh_pred)
        
        # 生成预测对比图
        self.plot_prediction_comparison(y_test, y_pred, cf_test_df, test_sample_indices)
        
        # 保存预测结果
        self.save_prediction_results(y_test, y_pred, test_sample_indices, metrics_econ, metrics_sh)
        
        return metrics_econ, metrics_sh
    
    def plot_training_accuracy(self, metrics):
        """绘制训练精度图"""
        if 'step_metrics' not in metrics:
            log_error("训练指标中缺少step_metrics")
            return
            
        step_metrics = metrics['step_metrics']
        horizon = len(step_metrics) // 2  # 除以2因为包含econ和sh
        
        steps = list(range(1, horizon + 1))
        econ_mae = [step_metrics[f'econ_step_{i}']['mae'] for i in steps]
        sh_mae = [step_metrics[f'sh_step_{i}']['mae'] for i in steps]
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(steps, econ_mae, 'b-o', label='CF_econ', linewidth=2, markersize=6)
        plt.plot(steps, sh_mae, 'r-s', label='CF_sh', linewidth=2, markersize=6)
        plt.xlabel('预测步长')
        plt.ylabel('平均绝对误差 (MAE)')
        plt.title('训练精度 - 各步长MAE')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 整体精度柱状图
        plt.subplot(1, 2, 2)
        overall_econ_mae = np.mean(econ_mae)
        overall_sh_mae = np.mean(sh_mae)
        
        plt.bar(['CF_econ', 'CF_sh'], [overall_econ_mae, overall_sh_mae], 
                color=['blue', 'red'], alpha=0.7)
        plt.ylabel('平均MAE')
        plt.title('整体训练精度')
        plt.grid(True, alpha=0.3)
        
        # 添加数值标签
        plt.text(0, overall_econ_mae + 0.001, f'{overall_econ_mae:.4f}', 
                ha='center', va='bottom')
        plt.text(1, overall_sh_mae + 0.001, f'{overall_sh_mae:.4f}', 
                ha='center', va='bottom')
        
        plt.tight_layout()
        
        save_path = self.results_dir / "training_accuracy.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        log_info(f"训练精度图保存至: {save_path}")
    
    def plot_prediction_comparison(self, y_true, y_pred, cf_df, sample_indices, viz_steps=[1, 5, 15, 30]):
        """绘制预测对比图"""
        horizon = self.config.get('horizon', 30)
        
        # 选择要可视化的步长
        n_viz = len(viz_steps)
        fig, axes = plt.subplots(2, n_viz, figsize=(5*n_viz, 10))
        
        if n_viz == 1:
            axes = axes.reshape(2, 1)
        
        for i, step in enumerate(viz_steps):
            if step > horizon:
                continue
                
            step_idx = step - 1  # 转换为0索引
            
            # CF_econ预测对比
            ax_econ = axes[0, i]
            econ_true = y_true[:, step_idx]
            econ_pred = y_pred[:, step_idx]
            
            # 选择部分数据点进行显示（避免图形过于密集）
            n_points = min(500, len(econ_true))
            indices = np.linspace(0, len(econ_true)-1, n_points, dtype=int)
            
            ax_econ.scatter(econ_true[indices], econ_pred[indices], alpha=0.6, s=20)
            ax_econ.plot([econ_true.min(), econ_true.max()], 
                        [econ_true.min(), econ_true.max()], 'r--', lw=2)
            ax_econ.set_xlabel('实际值')
            ax_econ.set_ylabel('预测值')
            ax_econ.set_title(f'CF_econ (第{step}步预测)')
            ax_econ.grid(True, alpha=0.3)
            
            # 计算并显示R²
            from sklearn.metrics import r2_score
            r2_econ = r2_score(econ_true, econ_pred)
            ax_econ.text(0.05, 0.95, f'R² = {r2_econ:.3f}', 
                        transform=ax_econ.transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))
            
            # CF_sh预测对比
            ax_sh = axes[1, i]
            sh_true = y_true[:, horizon + step_idx]
            sh_pred = y_pred[:, horizon + step_idx]
            
            ax_sh.scatter(sh_true[indices], sh_pred[indices], alpha=0.6, s=20, color='red')
            ax_sh.plot([sh_true.min(), sh_true.max()], 
                      [sh_true.min(), sh_true.max()], 'r--', lw=2)
            ax_sh.set_xlabel('实际值')
            ax_sh.set_ylabel('预测值')
            ax_sh.set_title(f'CF_sh (第{step}步预测)')
            ax_sh.grid(True, alpha=0.3)
            
            # 计算并显示R²
            r2_sh = r2_score(sh_true, sh_pred)
            ax_sh.text(0.05, 0.95, f'R² = {r2_sh:.3f}', 
                      transform=ax_sh.transAxes, bbox=dict(boxstyle="round", facecolor='lightcoral'))
        
        plt.tight_layout()
        
        save_path = self.results_dir / "prediction_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        log_info(f"预测对比图保存至: {save_path}")
        
        # 额外生成时间序列对比图
        self.plot_time_series_comparison(y_true, y_pred, sample_indices)
    
    def plot_time_series_comparison(self, y_true, y_pred, sample_indices, step=1):
        """绘制时间序列预测对比图"""
        horizon = self.config.get('horizon', 30)
        step_idx = step - 1
        
        # 选择显示的数据点数量
        n_display = min(1000, len(y_true))
        display_indices = np.linspace(0, len(y_true)-1, n_display, dtype=int)
        
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # CF_econ时间序列
        econ_true = y_true[display_indices, step_idx]
        econ_pred = y_pred[display_indices, step_idx]
        
        axes[0].plot(econ_true, 'b-', label='实际值', linewidth=2, alpha=0.8)
        axes[0].plot(econ_pred, 'r--', label='预测值', linewidth=2, alpha=0.8)
        axes[0].set_ylabel('CF_econ')
        axes[0].set_title(f'CF_econ 时间序列对比 (第{step}步预测)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # CF_sh时间序列
        sh_true = y_true[display_indices, horizon + step_idx]
        sh_pred = y_pred[display_indices, horizon + step_idx]
        
        axes[1].plot(sh_true, 'b-', label='实际值', linewidth=2, alpha=0.8)
        axes[1].plot(sh_pred, 'r--', label='预测值', linewidth=2, alpha=0.8)
        axes[1].set_ylabel('CF_sh')
        axes[1].set_xlabel('时间点')
        axes[1].set_title(f'CF_sh 时间序列对比 (第{step}步预测)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = self.results_dir / "time_series_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        log_info(f"时间序列对比图保存至: {save_path}")
    
    def save_prediction_results(self, y_true, y_pred, sample_indices, metrics_econ, metrics_sh):
        """保存预测结果"""
        horizon = self.config.get('horizon', 30)
        
        # 构造结果数据框
        results = []
        
        for i, idx in enumerate(sample_indices):
            row = {'sample_index': idx}
            
            # 添加CF_econ实际值和预测值
            for h in range(horizon):
                row[f'CF_econ_true_step_{h+1}'] = y_true[i, h]
                row[f'CF_econ_pred_step_{h+1}'] = y_pred[i, h]
            
            # 添加CF_sh实际值和预测值
            for h in range(horizon):
                row[f'CF_sh_true_step_{h+1}'] = y_true[i, horizon + h]
                row[f'CF_sh_pred_step_{h+1}'] = y_pred[i, horizon + h]
            
            results.append(row)
        
        results_df = pd.DataFrame(results)
        
        # 保存详细结果
        results_file = self.results_dir / "prediction_results.csv"
        results_df.to_csv(results_file, index=False)
        log_info(f"详细预测结果保存至: {results_file}")
        
        # 保存精度汇总
        metrics_summary = {
            'CF_econ_metrics': metrics_econ,
            'CF_sh_metrics': metrics_sh
        }
        
        metrics_file = self.results_dir / "prediction_metrics.joblib"
        joblib.dump(metrics_summary, metrics_file)
        log_info(f"预测精度指标保存至: {metrics_file}")
    
    def run_full_pipeline(self, data_file, train_ratio=0.7):
        """运行完整的训练预测流程"""
        log_info("开始CF训练预测完整流程...")
        
        try:
            # 1. 数据划分
            train_file, test_file, train_df, test_df = self.split_data(data_file, train_ratio)
            
            # 2. 训练模型
            model_info = self.train_model(train_file)
            
            # 3. 预测和评估
            metrics_econ, metrics_sh = self.predict_and_evaluate(model_info, test_file)
            
            # 4. 输出汇总信息
            self.print_summary(metrics_econ, metrics_sh)
            
            log_info("CF训练预测流程完成！")
            log_info(f"所有结果保存在: {self.results_dir}")
            
        except Exception as e:
            log_error(f"训练预测流程出错: {e}")
            raise
    
    def print_summary(self, metrics_econ, metrics_sh):
        """输出结果汇总"""
        print("\n" + "="*60)
        print("🎯 CF预测系统 - 结果汇总")
        print("="*60)
        
        # 计算平均精度
        horizon = len(metrics_econ)
        
        econ_mae_avg = np.mean([metrics_econ[f'step_{i+1}']['mae'] for i in range(horizon)])
        econ_rmse_avg = np.mean([metrics_econ[f'step_{i+1}']['rmse'] for i in range(horizon)])
        econ_r2_avg = np.mean([metrics_econ[f'step_{i+1}']['r2'] for i in range(horizon)])
        
        sh_mae_avg = np.mean([metrics_sh[f'step_{i+1}']['mae'] for i in range(horizon)])
        sh_rmse_avg = np.mean([metrics_sh[f'step_{i+1}']['rmse'] for i in range(horizon)])
        sh_r2_avg = np.mean([metrics_sh[f'step_{i+1}']['r2'] for i in range(horizon)])
        
        print(f"📊 CF_econ 平均精度:")
        print(f"   MAE:  {econ_mae_avg:.4f}")
        print(f"   RMSE: {econ_rmse_avg:.4f}")
        print(f"   R²:   {econ_r2_avg:.4f}")
        
        print(f"\n📊 CF_sh 平均精度:")
        print(f"   MAE:  {sh_mae_avg:.4f}")
        print(f"   RMSE: {sh_rmse_avg:.4f}")
        print(f"   R²:   {sh_r2_avg:.4f}")
        
        print(f"\n📁 输出文件:")
        print(f"   📈 训练精度图: training_accuracy.png")
        print(f"   📈 预测对比图: prediction_comparison.png")
        print(f"   📈 时间序列图: time_series_comparison.png")
        print(f"   📄 预测结果:   prediction_results.csv")
        print(f"   🔧 预测模型:   cf_prediction_model.joblib")
        
        print("="*60)

def main():
    """主函数"""
    # 创建训练预测系统
    trainer = CFTrainPredict()
    
    # 运行完整流程
    data_file = "../xinan_completed_data.csv"  # 原始数据文件
    trainer.run_full_pipeline(data_file, train_ratio=0.7)

if __name__ == "__main__":
    main()
