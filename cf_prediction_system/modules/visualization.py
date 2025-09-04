"""
可视化模块
实现训练精度图和预测对比图的绘制
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Tuple, Optional, Any
from config import Config
from utils import log_info, ensure_dir

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class Visualizer:
    """可视化器"""
    
    def __init__(self, config: Dict = None):
        """初始化可视化器"""
        self.config = config if config else Config.VIZ_CONFIG
        
        # 设置matplotlib样式
        try:
            plt.style.use('seaborn-v0_8')
        except:
            try:
                plt.style.use('seaborn')
            except:
                pass  # 使用默认样式
    
    def plot_training_accuracy(self, metrics: Dict[str, Any], 
                             save_path: str = None) -> str:
        """绘制训练精度图（每步MAE曲线）"""
        log_info("Creating training accuracy plot...")
        
        figsize = self.config.get('figsize', (12, 8))
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('训练精度评估 - 多步前视预测误差', fontsize=16, fontweight='bold')
        
        # 获取步长MAE数据
        step_mae = metrics.get('test_metrics', {}).get('step_mae', {})
        step_rmse = metrics.get('test_metrics', {}).get('step_rmse', {})
        target_mae = metrics.get('test_metrics', {}).get('target_mae', {})
        target_rmse = metrics.get('test_metrics', {}).get('target_rmse', {})
        
        # 1. 步长MAE曲线
        if step_mae:
            steps = list(step_mae.keys())
            mae_values = list(step_mae.values())
            
            axes[0, 0].plot(steps, mae_values, 'o-', linewidth=2, markersize=6)
            axes[0, 0].set_title('各预测步长的MAE', fontsize=14)
            axes[0, 0].set_xlabel('预测步长 (h)')
            axes[0, 0].set_ylabel('平均绝对误差 (MAE)')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].set_xticks(steps[::max(1, len(steps)//10)])
        
        # 2. 步长RMSE曲线
        if step_rmse:
            steps = list(step_rmse.keys())
            rmse_values = list(step_rmse.values())
            
            axes[0, 1].plot(steps, rmse_values, 'o-', color='orange', linewidth=2, markersize=6)
            axes[0, 1].set_title('各预测步长的RMSE', fontsize=14)
            axes[0, 1].set_xlabel('预测步长 (h)')
            axes[0, 1].set_ylabel('均方根误差 (RMSE)')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].set_xticks(steps[::max(1, len(steps)//10)])
        
        # 3. 目标对比
        if target_mae:
            targets = list(target_mae.keys())
            mae_values = list(target_mae.values())
            rmse_values = [target_rmse.get(t, 0) for t in targets]
            
            x = np.arange(len(targets))
            width = 0.35
            
            axes[1, 0].bar(x - width/2, mae_values, width, label='MAE', alpha=0.8)
            axes[1, 0].bar(x + width/2, rmse_values, width, label='RMSE', alpha=0.8)
            axes[1, 0].set_title('不同目标的预测误差', fontsize=14)
            axes[1, 0].set_xlabel('目标变量')
            axes[1, 0].set_ylabel('误差值')
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(targets)
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. 整体统计信息
        axes[1, 1].axis('off')
        info_text = self._create_training_info_text(metrics)
        axes[1, 1].text(0.1, 0.9, info_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图片
        if save_path is None:
            save_path = 'viz_train_accuracy.png'
        
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=self.config.get('dpi', 300), bbox_inches='tight')
        plt.close()
        
        log_info(f"Training accuracy plot saved to: {save_path}")
        return save_path
    
    def plot_prediction_comparison(self, df: pd.DataFrame, predictions: Dict[str, Any],
                                 step_h: int = 1, save_path: str = None,
                                 time_col: str = None) -> str:
        """绘制预测对比图（真实值 vs 预测值）"""
        log_info(f"Creating prediction comparison plot for step h={step_h}...")
        
        figsize = self.config.get('figsize', (14, 10))
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        fig.suptitle(f'CF预测对比 - 第{step_h}步预测', fontsize=16, fontweight='bold')
        
        # 获取时间轴
        if time_col and time_col in df.columns:
            time_axis = df[time_col]
            xlabel = '时间'
        else:
            time_axis = df.index
            xlabel = '样本索引'
        
        # 1. CF_econ预测对比
        self._plot_cf_comparison(axes[0], df, predictions, 'CF_econ', step_h, 
                               time_axis, '省煤器清洁因子 (CF_econ)')
        
        # 2. CF_sh预测对比
        self._plot_cf_comparison(axes[1], df, predictions, 'CF_sh', step_h,
                               time_axis, '过热器清洁因子 (CF_sh)')
        
        # 设置x轴标签
        for ax in axes:
            ax.set_xlabel(xlabel)
            if time_col and time_col in df.columns:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
                ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        # 保存图片
        if save_path is None:
            save_path = f'viz_infer_true_pred_h{step_h}.png'
        
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=self.config.get('dpi', 300), bbox_inches='tight')
        plt.close()
        
        log_info(f"Prediction comparison plot saved to: {save_path}")
        return save_path
    
    def _plot_cf_comparison(self, ax, df: pd.DataFrame, predictions: Dict[str, Any],
                          cf_type: str, step_h: int, time_axis, title: str):
        """绘制单个CF的对比图"""
        # 真实值
        if cf_type in df.columns:
            true_values = df[cf_type]
            ax.plot(time_axis, true_values, label='真实值', linewidth=1.5, alpha=0.8)
        
        # 预测值
        pred_data = predictions.get('predictions', {})
        if cf_type in pred_data:
            pred_values = pred_data[cf_type]
            if len(pred_values) >= step_h:
                # 创建预测时间轴
                start_idx = predictions.get('start_index', 0)
                pred_time = time_axis.iloc[start_idx + step_h - 1:start_idx + step_h - 1 + len(pred_values)]
                
                ax.plot(pred_time, pred_values, label=f'第{step_h}步预测', 
                       linewidth=2, alpha=0.9, linestyle='--')
        
        ax.set_title(title, fontsize=14)
        ax.set_ylabel('清洁因子值')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    def plot_cf_construction_diagnosis(self, diagnosis_data: Dict[str, pd.DataFrame],
                                     save_path: str = None) -> str:
        """绘制CF构造诊断图"""
        log_info("Creating CF construction diagnosis plot...")
        
        figsize = (15, 10)
        n_plots = len(diagnosis_data)
        fig, axes = plt.subplots(n_plots, 3, figsize=figsize)
        
        if n_plots == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('CF构造诊断 - 基线模型效果', fontsize=16, fontweight='bold')
        
        for i, (cf_type, diag_df) in enumerate(diagnosis_data.items()):
            # 1. 真实值 vs 预测值散点图
            axes[i, 0].scatter(diag_df['y_true'], diag_df['y_pred'], alpha=0.6, s=20)
            min_val = min(diag_df['y_true'].min(), diag_df['y_pred'].min())
            max_val = max(diag_df['y_true'].max(), diag_df['y_pred'].max())
            axes[i, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            axes[i, 0].set_xlabel('真实值')
            axes[i, 0].set_ylabel('预测值')
            axes[i, 0].set_title(f'{cf_type.upper()} - 预测准确性')
            axes[i, 0].grid(True, alpha=0.3)
            
            # 2. 残差分布
            axes[i, 1].hist(diag_df['residual'], bins=50, alpha=0.7, edgecolor='black')
            axes[i, 1].axvline(0, color='red', linestyle='--', alpha=0.8)
            axes[i, 1].set_xlabel('残差')
            axes[i, 1].set_ylabel('频次')
            axes[i, 1].set_title(f'{cf_type.upper()} - 残差分布')
            axes[i, 1].grid(True, alpha=0.3)
            
            # 3. 绝对残差时间序列
            sample_indices = diag_df.index[:2000]  # 只显示前2000个样本
            axes[i, 2].plot(sample_indices, diag_df.loc[sample_indices, 'abs_residual'], 
                          linewidth=1, alpha=0.8)
            axes[i, 2].set_xlabel('样本索引')
            axes[i, 2].set_ylabel('绝对残差')
            axes[i, 2].set_title(f'{cf_type.upper()} - 绝对残差序列')
            axes[i, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        if save_path is None:
            save_path = 'cf_construction_diagnosis.png'
        
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=self.config.get('dpi', 300), bbox_inches='tight')
        plt.close()
        
        log_info(f"CF construction diagnosis plot saved to: {save_path}")
        return save_path
    
    def plot_cf_time_series(self, cf_df: pd.DataFrame, time_col: str = None,
                           save_path: str = None) -> str:
        """绘制CF时间序列图"""
        log_info("Creating CF time series plot...")
        
        figsize = self.config.get('figsize', (14, 8))
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
        fig.suptitle('清洁因子时间序列', fontsize=16, fontweight='bold')
        
        # 获取时间轴
        if time_col and time_col in cf_df.columns:
            time_axis = cf_df[time_col]
            xlabel = '时间'
        else:
            time_axis = cf_df.index
            xlabel = '样本索引'
        
        # 1. CF_econ时间序列
        if 'CF_econ' in cf_df.columns:
            cf_econ = cf_df['CF_econ'].dropna()
            axes[0].plot(time_axis[:len(cf_econ)], cf_econ, linewidth=1.5, alpha=0.8)
            axes[0].set_title('省煤器清洁因子 (CF_econ)', fontsize=14)
            axes[0].set_ylabel('CF值')
            axes[0].grid(True, alpha=0.3)
            axes[0].set_ylim(0, 1)
        
        # 2. CF_sh时间序列
        if 'CF_sh' in cf_df.columns:
            cf_sh = cf_df['CF_sh'].dropna()
            axes[1].plot(time_axis[:len(cf_sh)], cf_sh, linewidth=1.5, alpha=0.8, color='orange')
            axes[1].set_title('过热器清洁因子 (CF_sh)', fontsize=14)
            axes[1].set_ylabel('CF值')
            axes[1].grid(True, alpha=0.3)
            axes[1].set_ylim(0, 1)
        
        axes[1].set_xlabel(xlabel)
        
        # 时间轴格式化
        if time_col and time_col in cf_df.columns:
            for ax in axes:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
                ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        # 保存图片
        if save_path is None:
            save_path = 'cf_time_series.png'
        
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=self.config.get('dpi', 300), bbox_inches='tight')
        plt.close()
        
        log_info(f"CF time series plot saved to: {save_path}")
        return save_path
    
    def _create_training_info_text(self, metrics: Dict[str, Any]) -> str:
        """创建训练信息文本"""
        train_stats = metrics
        test_metrics = metrics.get('test_metrics', {})
        
        info_lines = [
            "模型训练统计信息:",
            f"训练样本数: {train_stats.get('train_samples', 'N/A')}",
            f"测试样本数: {train_stats.get('test_samples', 'N/A')}",
            f"特征数量: {train_stats.get('n_features', 'N/A')}",
            f"目标数量: {train_stats.get('n_targets', 'N/A')}",
            "",
            "测试集整体性能:",
            f"总体MAE: {test_metrics.get('overall_mae', 0):.4f}",
            f"总体RMSE: {test_metrics.get('overall_rmse', 0):.4f}",
        ]
        
        # 添加目标特定的性能
        target_mae = test_metrics.get('target_mae', {})
        if target_mae:
            info_lines.append("")
            info_lines.append("各目标MAE:")
            for target, mae in target_mae.items():
                info_lines.append(f"{target}: {mae:.4f}")
        
        return "\n".join(info_lines)

# 导入os模块
import os
