"""
训练主程序
整合所有模块实现完整的训练流程
"""
import os
import sys
import argparse
from datetime import datetime

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import (log_info, log_error, get_timestamp, ensure_dir, 
                  save_json, create_bundle_structure)
from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor
from modules.supervisor import SupervisedLearner
from modules.visualization import Visualizer
from modules.blowing_detector import BlowingDetector

class CFPredictionTrainer:
    """CF预测系统训练器"""
    
    def __init__(self, args):
        """初始化训练器"""
        self.args = args
        
        # 创建输出目录
        self.timestamp = get_timestamp()
        self.output_dir = os.path.join(args.output_dir, f"train_{self.timestamp}")
        ensure_dir(self.output_dir)
        
        # 创建bundle目录结构
        self.bundle_paths = create_bundle_structure(
            os.path.join(self.output_dir, "bundle")
        )
        
        # 初始化各个模块
        self.data_processor = DataProcessor()
        self.cf_constructor = CFConstructor()
        self.supervisor = SupervisedLearner()
        self.visualizer = Visualizer()
        self.blowing_detector = BlowingDetector()
        
        # 存储训练结果
        self.results = {
            'timestamp': self.timestamp,
            'config': vars(args),
            'data_summary': {},
            'cf_construction': {},
            'supervised_learning': {},
            'blowing_detection': {},
            'file_paths': {}
        }
    
    def load_and_process_data(self):
        """加载和预处理数据"""
        log_info("Step 1: Loading and processing data...")
        
        # 处理数据
        processed_df = self.data_processor.process(
            file_path=self.args.data_file,
            time_col=self.args.time_col,
            downsample=self.args.downsample
        )
        
        # 获取数据摘要
        data_summary = self.data_processor.get_feature_summary(processed_df)
        quality_report = self.data_processor.get_quality_report()
        
        self.results['data_summary'] = {
            'feature_summary': data_summary,
            'quality_report': quality_report
        }
        
        log_info(f"Data processing completed. Shape: {processed_df.shape}")
        return processed_df
    
    def construct_cf(self, df):
        """构造清洁因子"""
        log_info("Step 2: Constructing Cleanliness Factors...")
        
        # 构造CF
        cf_df, cf_results = self.cf_constructor.construct_both_cf(df)
        
        # 保存CF构造结果
        self.results['cf_construction'] = cf_results
        
        # 保存基线模型和参数
        cf_model_dir = os.path.join(self.bundle_paths['models_dir'], 'cf_models')
        cf_model_paths = self.cf_constructor.save_models(cf_model_dir)
        self.results['file_paths']['cf_models'] = cf_model_paths
        
        # 保存诊断数据
        diagnosis_data = self.cf_constructor.get_diagnosis_data()
        diagnosis_dir = self.bundle_paths['diagnosis_dir']
        ensure_dir(diagnosis_dir)
        
        for cf_type, diag_df in diagnosis_data.items():
            diag_file = os.path.join(diagnosis_dir, f'{cf_type}_baseline_diagnosis.csv')
            diag_df.to_csv(diag_file, index=True)
            log_info(f"Saved {cf_type} diagnosis data to {diag_file}")
        
        # 保存CF时间序列
        cf_file = os.path.join(self.output_dir, 'cf_timeseries.csv')
        cf_df.to_csv(cf_file, index=True)
        self.results['file_paths']['cf_timeseries'] = cf_file
        
        log_info("CF construction completed")
        return cf_df
    
    def train_supervisor(self, df, cf_df):
        """训练监督学习模型"""
        log_info("Step 3: Training supervised learning model...")
        
        # 确定可用的CF列
        cf_cols = [col for col in ['CF_econ', 'CF_sh'] if col in cf_df.columns]
        if not cf_cols:
            raise ValueError("No CF columns available for supervised learning")
        
        # 合并数据
        combined_df = df.join(cf_df, how='inner')
        
        # 创建监督学习数据集
        X, y = self.supervisor.create_supervised_dataset(combined_df, cf_cols)
        
        # 训练模型
        train_stats = self.supervisor.train(X, y)
        
        # 保存监督学习结果
        self.results['supervised_learning'] = train_stats
        
        # 保存监督学习模型
        sup_model_file = os.path.join(self.bundle_paths['models_dir'], 'supervisor_model.joblib')
        self.supervisor.save_model(sup_model_file)
        self.results['file_paths']['supervisor_model'] = sup_model_file
        
        log_info("Supervised learning training completed")
        return train_stats
    
    def detect_blowing_events(self, df, cf_df):
        """检测吹灰事件"""
        log_info("Step 4: Detecting blowing events...")
        
        # 检测吹灰事件
        blowing_results = self.blowing_detector.detect_blowing_events(df, cf_df)
        
        # 保存吹灰检测结果
        self.results['blowing_detection'] = blowing_results
        
        # 保存详细结果
        blowing_file = os.path.join(self.output_dir, 'blowing_detection.json')
        self.blowing_detector.save_blowing_results(blowing_file)
        self.results['file_paths']['blowing_detection'] = blowing_file
        
        log_info(f"Blowing detection completed. Found {blowing_results['n_events']} events.")
        return blowing_results
    
    def create_visualizations(self, train_stats):
        """创建可视化图表"""
        log_info("Step 5: Creating visualizations...")
        
        # 1. 训练精度图
        train_plot_file = os.path.join(self.output_dir, 'viz_train_accuracy.png')
        self.visualizer.plot_training_accuracy(train_stats, train_plot_file)
        self.results['file_paths']['train_accuracy_plot'] = train_plot_file
        
        # 2. CF诊断图
        diagnosis_data = self.cf_constructor.get_diagnosis_data()
        if diagnosis_data:
            diag_plot_file = os.path.join(self.output_dir, 'cf_construction_diagnosis.png')
            self.visualizer.plot_cf_construction_diagnosis(diagnosis_data, diag_plot_file)
            self.results['file_paths']['cf_diagnosis_plot'] = diag_plot_file
        
        log_info("Visualizations created successfully")
    
    def save_metadata(self):
        """保存元数据和配置"""
        log_info("Saving metadata and configuration...")
        
        # 准备元数据
        metadata = {
            'timestamp': self.timestamp,
            'data_config': Config.DATA_CONFIG,
            'model_config': Config.MODEL_CONFIG,
            'feature_columns': Config.FEATURE_COLUMNS,
            'blowing_config': Config.BLOWING_CONFIG,
            'training_args': vars(self.args),
            'lookback': self.supervisor.lookback,
            'horizon': self.supervisor.horizon,
            'stride': self.supervisor.stride,
            'feature_columns_used': self.supervisor.feature_columns,
            'target_columns_used': self.supervisor.target_columns
        }
        
        # 保存元数据
        save_json(metadata, self.bundle_paths['meta_file'])
        
        # 保存训练指标
        save_json(self.results, self.bundle_paths['metrics_file'])
        
        # 保存完整结果
        full_results_file = os.path.join(self.output_dir, 'training_results.json')
        save_json(self.results, full_results_file)
        
        log_info(f"Metadata saved to {self.bundle_paths['meta_file']}")
        log_info(f"Full results saved to {full_results_file}")
    
    def train(self):
        """执行完整的训练流程"""
        log_info("="*60)
        log_info("Starting CF Prediction System Training")
        log_info("="*60)
        
        try:
            # 1. 数据预处理
            processed_df = self.load_and_process_data()
            
            # 2. 构造清洁因子
            cf_df = self.construct_cf(processed_df)
            
            # 3. 训练监督学习模型
            train_stats = self.train_supervisor(processed_df, cf_df)
            
            # 4. 检测吹灰事件（可选）
            if self.args.detect_blowing:
                blowing_results = self.detect_blowing_events(processed_df, cf_df)
            
            # 5. 创建可视化
            self.create_visualizations(train_stats)
            
            # 6. 保存元数据
            self.save_metadata()
            
            # 训练完成
            log_info("="*60)
            log_info("Training completed successfully!")
            log_info(f"Output directory: {self.output_dir}")
            log_info(f"Bundle directory: {self.bundle_paths['bundle_dir']}")
            log_info("="*60)
            
            return self.results
            
        except Exception as e:
            log_error(f"Training failed: {e}")
            raise

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CF Prediction System Training')
    
    # 基本参数
    parser.add_argument('--data_file', type=str, required=True,
                       help='Path to the data file (CSV or XLSX)')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')
    
    # 数据处理参数
    parser.add_argument('--time_col', type=str, default='date',
                       help='Time column name')
    parser.add_argument('--downsample', type=str, default=None,
                       help='Downsample frequency (e.g., "10S", "1T"). Use "none" to disable')
    
    # 模型参数
    parser.add_argument('--lookback', type=int, default=120,
                       help='Lookback window size')
    parser.add_argument('--horizon', type=int, default=30,
                       help='Prediction horizon')
    parser.add_argument('--stride', type=int, default=3,
                       help='Sampling stride')
    parser.add_argument('--n_estimators', type=int, default=200,
                       help='Number of estimators for ensemble models')
    
    # 其他选项
    parser.add_argument('--detect_blowing', action='store_true',
                       help='Enable blowing event detection')
    parser.add_argument('--add_m60', action='store_true',
                       help='Add 60-minute moving average features')
    
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数
    args = parse_arguments()
    
    # 验证输入文件
    if not os.path.exists(args.data_file):
        log_error(f"Data file not found: {args.data_file}")
        return 1
    
    # 更新配置
    if args.downsample and args.downsample.lower() == 'none':
        args.downsample = None
    
    Config.MODEL_CONFIG['lookback'] = args.lookback
    Config.MODEL_CONFIG['horizon'] = args.horizon
    Config.MODEL_CONFIG['stride'] = args.stride
    Config.MODEL_CONFIG['supervisor_params']['n_estimators'] = args.n_estimators
    Config.DATA_CONFIG['add_m60'] = args.add_m60
    
    try:
        # 创建训练器并执行训练
        trainer = CFPredictionTrainer(args)
        results = trainer.train()
        
        log_info("Training pipeline completed successfully!")
        return 0
        
    except Exception as e:
        log_error(f"Training pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
