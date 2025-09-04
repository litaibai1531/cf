"""
推理主程序
实现基于训练好的模型进行预测的流程
"""
import os
import sys
import argparse
from datetime import datetime

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import (log_info, log_error, get_timestamp, ensure_dir, 
                  save_json, load_json, load_model)
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import SupervisedLearning
from modules.visualization import Visualizer
from modules.blowing_detector import BlowingDetector

class CFPredictionInferencer:
    """CF预测系统推理器"""
    
    def __init__(self, args):
        """初始化推理器"""
        self.args = args
        
        # 创建输出目录
        self.timestamp = get_timestamp()
        self.output_dir = os.path.join(args.output_dir, f"infer_{self.timestamp}")
        ensure_dir(self.output_dir)
        
        # 验证bundle路径
        if not os.path.exists(args.bundle_dir):
            raise ValueError(f"Bundle directory not found: {args.bundle_dir}")
        
        # 加载元数据
        meta_file = os.path.join(args.bundle_dir, 'meta.json')
        if not os.path.exists(meta_file):
            raise ValueError(f"Meta file not found: {meta_file}")
        
        self.metadata = load_json(meta_file)
        log_info("Loaded training metadata")
        
        # 初始化各个模块
        self.data_processor = DataProcessor()
        self.cf_constructor = CFConstructor()
        self.supervisor = SupervisedLearning()
        self.visualizer = Visualizer()
        self.blowing_detector = BlowingDetector()
        
        # 加载训练好的模型
        self.load_trained_models()
        
        # 存储推理结果
        self.results = {
            'timestamp': self.timestamp,
            'config': vars(args),
            'metadata': self.metadata,
            'predictions': {},
            'file_paths': {}
        }
    
    def load_trained_models(self):
        """加载训练好的模型"""
        log_info("Loading trained models...")
        
        # 加载CF构造模型
        cf_models_dir = os.path.join(self.args.bundle_dir, 'models', 'cf_models')
        if os.path.exists(cf_models_dir):
            self.cf_constructor.load_models(cf_models_dir)
            log_info("CF construction models loaded")
        else:
            log_error(f"CF models directory not found: {cf_models_dir}")
            raise ValueError("CF models not found")
        
        # 加载监督学习模型
        sup_model_file = os.path.join(self.args.bundle_dir, 'models', 'supervisor_model.joblib')
        if os.path.exists(sup_model_file):
            self.supervisor.load_model(sup_model_file)
            log_info("Supervised learning model loaded")
        else:
            log_error(f"Supervisor model not found: {sup_model_file}")
            raise ValueError("Supervisor model not found")
    
    def load_and_process_data(self):
        """加载和预处理数据"""
        log_info("Step 1: Loading and processing inference data...")
        
        # 使用训练时的配置进行数据处理
        time_col = self.args.time_col or self.metadata['training_args'].get('time_col')
        downsample = self.args.downsample or self.metadata['training_args'].get('downsample')
        
        # 处理数据
        processed_df = self.data_processor.process(
            file_path=self.args.data_file,
            time_col=time_col,
            downsample=downsample
        )
        
        log_info(f"Data processing completed. Shape: {processed_df.shape}")
        return processed_df
    
    def construct_cf_inference(self, df):
        """推理时构造清洁因子"""
        log_info("Step 2: Constructing CF using trained baseline models...")
        
        cf_data = {}
        
        # 使用训练好的ECON基线模型预测CF
        if self.cf_constructor.econ_baseline_model is not None:
            try:
                y_pred_econ, cf_econ = self.cf_constructor.predict_with_baseline(df, 'econ')
                cf_data['CF_econ'] = cf_econ
                log_info("CF_econ constructed successfully")
            except Exception as e:
                log_error(f"Failed to construct CF_econ: {e}")
                cf_data['CF_econ'] = pd.Series(np.nan, index=df.index)
        
        # 使用训练好的SH基线模型预测CF
        if self.cf_constructor.sh_baseline_model is not None:
            try:
                y_pred_sh, cf_sh = self.cf_constructor.predict_with_baseline(df, 'sh')
                cf_data['CF_sh'] = cf_sh
                log_info("CF_sh constructed successfully")
            except Exception as e:
                log_error(f"Failed to construct CF_sh: {e}")
                cf_data['CF_sh'] = pd.Series(np.nan, index=df.index)
        
        # 创建CF DataFrame
        cf_df = pd.DataFrame(cf_data, index=df.index)
        
        # 保存CF时间序列
        cf_file = os.path.join(self.output_dir, 'cf_timeseries_infer.csv')
        cf_df.to_csv(cf_file, index=True)
        self.results['file_paths']['cf_timeseries'] = cf_file
        
        log_info("CF construction for inference completed")
        return cf_df
    
    def predict_multi_step(self, df, cf_df):
        """执行多步预测"""
        log_info("Step 3: Performing multi-step predictions...")
        
        # 确定可用的CF列
        cf_cols = [col for col in ['CF_econ', 'CF_sh'] if col in cf_df.columns and cf_df[col].notnull().any()]
        
        if not cf_cols:
            raise ValueError("No valid CF columns available for prediction")
        
        # 合并数据
        combined_df = df.join(cf_df, how='inner')
        
        # 执行多步预测
        lookback = self.metadata.get('lookback', 120)
        horizon = self.metadata.get('horizon', 30)
        
        # 选择多个预测起始点
        max_start = len(combined_df) - horizon - 1
        min_start = lookback
        
        if max_start <= min_start:
            raise ValueError(f"Insufficient data for prediction. Need at least {lookback + horizon} samples")
        
        # 选择预测点（每隔一定间隔选择一个）
        prediction_interval = max(1, (max_start - min_start) // 20)  # 最多20个预测点
        start_indices = list(range(min_start, max_start, prediction_interval))
        
        all_predictions = []
        for start_idx in start_indices:
            try:
                pred_result = self.supervisor.predict_multi_step(combined_df, cf_cols, start_idx)
                pred_result['start_time'] = combined_df.index[start_idx] if hasattr(combined_df.index[start_idx], 'strftime') else start_idx
                all_predictions.append(pred_result)
            except Exception as e:
                log_error(f"Prediction failed at index {start_idx}: {e}")
        
        # 保存预测结果
        predictions_file = os.path.join(self.output_dir, 'predictions.csv')
        self.save_predictions_to_csv(all_predictions, predictions_file, cf_cols)
        self.results['file_paths']['predictions'] = predictions_file
        
        self.results['predictions'] = {
            'cf_columns': cf_cols,
            'n_prediction_points': len(all_predictions),
            'lookback': lookback,
            'horizon': horizon,
            'prediction_results': all_predictions
        }
        
        log_info(f"Multi-step predictions completed. Generated {len(all_predictions)} prediction sequences.")
        return all_predictions
    
    def save_predictions_to_csv(self, predictions, file_path, cf_cols):
        """保存预测结果到CSV文件"""
        import pandas as pd
        
        rows = []
        for i, pred in enumerate(predictions):
            base_row = {
                'prediction_id': i + 1,
                'start_index': pred['start_index'],
                'start_time': pred.get('start_time', ''),
                'horizon': pred['horizon']
            }
            
            # 添加每个CF的每个步长的预测值
            for cf_col in cf_cols:
                if cf_col in pred['predictions']:
                    for h, value in enumerate(pred['predictions'][cf_col], 1):
                        base_row[f'{cf_col}_h{h}'] = value
            
            rows.append(base_row)
        
        pred_df = pd.DataFrame(rows)
        pred_df.to_csv(file_path, index=False)
        log_info(f"Predictions saved to {file_path}")
    
    def create_prediction_visualizations(self, df, cf_df, predictions):
        """创建预测可视化"""
        log_info("Step 4: Creating prediction visualizations...")
        
        if not predictions:
            log_error("No predictions available for visualization")
            return
        
        # 选择一个典型的预测结果进行可视化
        viz_pred = predictions[len(predictions)//2]  # 选择中间的预测结果
        
        # 创建预测对比图（不同步长）
        for viz_h in [1, 5, 10]:
            if viz_h <= viz_pred['horizon']:
                plot_file = os.path.join(self.output_dir, f'viz_infer_true_pred_h{viz_h}.png')
                
                # 准备时间列
                time_col = self.args.time_col or self.metadata['training_args'].get('time_col')
                
                self.visualizer.plot_prediction_comparison(
                    df=cf_df,  # 使用CF数据进行对比
                    predictions=viz_pred,
                    step_h=viz_h,
                    save_path=plot_file,
                    time_col=time_col
                )
                
                self.results['file_paths'][f'prediction_plot_h{viz_h}'] = plot_file
        
        # 创建CF时间序列图
        time_col = self.args.time_col or self.metadata['training_args'].get('time_col')
        cf_ts_plot = os.path.join(self.output_dir, 'cf_timeseries_plot.png')
        
        # 合并时间列到cf_df中进行可视化
        if time_col and time_col in df.columns:
            cf_with_time = cf_df.copy()
            cf_with_time[time_col] = df[time_col]
            self.visualizer.plot_cf_time_series(cf_with_time, time_col, cf_ts_plot)
        else:
            self.visualizer.plot_cf_time_series(cf_df, None, cf_ts_plot)
        
        self.results['file_paths']['cf_timeseries_plot'] = cf_ts_plot
        
        log_info("Prediction visualizations created successfully")
    
    def detect_blowing_events_inference(self, df, cf_df):
        """推理时检测吹灰事件"""
        if not self.args.detect_blowing:
            return None
        
        log_info("Step 5: Detecting blowing events in inference data...")
        
        # 检测吹灰事件
        blowing_results = self.blowing_detector.detect_blowing_events(df, cf_df)
        
        # 保存结果
        blowing_file = os.path.join(self.output_dir, 'blowing_detection_infer.json')
        self.blowing_detector.save_blowing_results(blowing_file)
        self.results['file_paths']['blowing_detection'] = blowing_file
        
        self.results['blowing_detection'] = blowing_results
        
        log_info(f"Blowing detection completed. Found {blowing_results['n_events']} events.")
        return blowing_results
    
    def save_inference_results(self):
        """保存推理结果"""
        log_info("Saving inference results...")
        
        # 保存完整结果
        results_file = os.path.join(self.output_dir, 'inference_results.json')
        save_json(self.results, results_file)
        
        # 创建结果摘要
        summary = {
            'timestamp': self.timestamp,
            'data_file': self.args.data_file,
            'bundle_dir': self.args.bundle_dir,
            'output_dir': self.output_dir,
            'n_predictions': self.results['predictions'].get('n_prediction_points', 0),
            'cf_columns': self.results['predictions'].get('cf_columns', []),
            'horizon': self.results['predictions'].get('horizon', 0),
            'files_generated': list(self.results['file_paths'].keys())
        }
        
        summary_file = os.path.join(self.output_dir, 'inference_summary.json')
        save_json(summary, summary_file)
        
        log_info(f"Inference results saved to {results_file}")
        log_info(f"Inference summary saved to {summary_file}")
    
    def infer(self):
        """执行完整的推理流程"""
        log_info("="*60)
        log_info("Starting CF Prediction System Inference")
        log_info("="*60)
        
        try:
            # 1. 数据预处理
            processed_df = self.load_and_process_data()
            
            # 2. 构造清洁因子
            cf_df = self.construct_cf_inference(processed_df)
            
            # 3. 执行多步预测
            predictions = self.predict_multi_step(processed_df, cf_df)
            
            # 4. 创建可视化
            self.create_prediction_visualizations(processed_df, cf_df, predictions)
            
            # 5. 检测吹灰事件（可选）
            if self.args.detect_blowing:
                blowing_results = self.detect_blowing_events_inference(processed_df, cf_df)
            
            # 6. 保存结果
            self.save_inference_results()
            
            # 推理完成
            log_info("="*60)
            log_info("Inference completed successfully!")
            log_info(f"Output directory: {self.output_dir}")
            log_info(f"Generated {self.results['predictions'].get('n_prediction_points', 0)} prediction sequences")
            log_info("="*60)
            
            return self.results
            
        except Exception as e:
            log_error(f"Inference failed: {e}")
            raise

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CF Prediction System Inference')
    
    # 基本参数
    parser.add_argument('--data_file', type=str, required=True,
                       help='Path to the inference data file (CSV or XLSX)')
    parser.add_argument('--bundle_dir', type=str, required=True,
                       help='Path to the trained model bundle directory')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                       help='Output directory for predictions')
    
    # 数据处理参数（可选，优先使用训练时的配置）
    parser.add_argument('--time_col', type=str, default=None,
                       help='Time column name (if different from training)')
    parser.add_argument('--downsample', type=str, default=None,
                       help='Downsample frequency (if different from training)')
    
    # 可视化参数
    parser.add_argument('--viz_h', type=int, default=1,
                       help='Visualization horizon step (default: 1)')
    
    # 其他选项
    parser.add_argument('--detect_blowing', action='store_true',
                       help='Enable blowing event detection')
    
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数
    args = parse_arguments()
    
    # 验证输入文件
    if not os.path.exists(args.data_file):
        log_error(f"Data file not found: {args.data_file}")
        return 1
    
    if not os.path.exists(args.bundle_dir):
        log_error(f"Bundle directory not found: {args.bundle_dir}")
        return 1
    
    try:
        # 创建推理器并执行推理
        inferencer = CFPredictionInferencer(args)
        results = inferencer.infer()
        
        log_info("Inference pipeline completed successfully!")
        return 0
        
    except Exception as e:
        log_error(f"Inference pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    import pandas as pd
    import numpy as np
    exit_code = main()
    sys.exit(exit_code)
