"""
数据预处理模块
实现数据清洗、数值化、重采样等功能
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from config import Config
from utils import log_info, log_error, numerical_columns, check_data_quality

class DataProcessor:
    """数据预处理器"""
    
    def __init__(self, config: Dict = None):
        """初始化数据处理器"""
        self.config = config if config else Config.DATA_CONFIG
        self.processed_data = None
        self.quality_report = None
        
    def load_data(self, file_path: str, time_col: str = None) -> pd.DataFrame:
        """加载数据文件"""
        log_info(f"Loading data from: {file_path}")
        
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            
            log_info(f"Data loaded successfully. Shape: {df.shape}")
            
            # 处理时间列
            if time_col and time_col in df.columns:
                try:
                    df[time_col] = pd.to_datetime(df[time_col])
                    df = df.sort_values(time_col).reset_index(drop=True)
                    log_info(f"Time column '{time_col}' processed successfully")
                except Exception as e:
                    log_error(f"Failed to process time column '{time_col}': {e}")
            
            return df
            
        except Exception as e:
            log_error(f"Failed to load data: {e}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据清洗"""
        log_info("Starting data cleaning...")
        
        # 创建副本
        cleaned_df = df.copy()
        
        # 数值化处理
        numeric_cols = numerical_columns(cleaned_df, exclude_cols=[self.config.get('time_col')])
        for col in numeric_cols:
            if col in cleaned_df.columns:
                cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
        
        # 记录清洗前后的统计信息
        original_shape = df.shape
        cleaned_shape = cleaned_df.shape
        log_info(f"Data cleaning completed. Shape: {original_shape} -> {cleaned_shape}")
        
        return cleaned_df
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = 'median') -> pd.DataFrame:
        """处理缺失值"""
        log_info(f"Handling missing values using method: {method}")
        
        filled_df = df.copy()
        numeric_cols = numerical_columns(filled_df, exclude_cols=[self.config.get('time_col')])
        
        missing_counts = {}
        for col in numeric_cols:
            if col in filled_df.columns:
                missing_count = filled_df[col].isnull().sum()
                missing_counts[col] = missing_count
                
                if missing_count > 0:
                    if method == 'median':
                        fill_value = filled_df[col].median()
                    elif method == 'mean':
                        fill_value = filled_df[col].mean()
                    elif method == 'forward':
                        filled_df[col] = filled_df[col].fillna(method='ffill')
                        continue
                    elif method == 'backward':
                        filled_df[col] = filled_df[col].fillna(method='bfill')
                        continue
                    else:
                        fill_value = 0
                    
                    filled_df[col] = filled_df[col].fillna(fill_value)
        
        total_missing = sum(missing_counts.values())
        log_info(f"Filled {total_missing} missing values across {len([k for k, v in missing_counts.items() if v > 0])} columns")
        
        return filled_df
    
    def resample_data(self, df: pd.DataFrame, time_col: str, 
                     freq: str = '10S') -> Optional[pd.DataFrame]:
        """重采样数据"""
        if not time_col or time_col not in df.columns:
            log_info("No time column specified or found, skipping resampling")
            return df
        
        if freq is None or freq.lower() == 'none':
            log_info("Resampling disabled")
            return df
        
        try:
            log_info(f"Resampling data to frequency: {freq}")
            
            # 设置时间索引
            df_resampled = df.set_index(time_col)
            
            # 获取数值列
            numeric_cols = numerical_columns(df_resampled)
            
            # 重采样（取平均值，并使用前向填充处理NaN）
            freq_clean = freq.replace('S', 's')  # 修复弃用警告
            df_resampled = df_resampled[numeric_cols].resample(freq_clean).mean()
            
            # 前向填充NaN值以避免数据丢失
            df_resampled = df_resampled.fillna(method='ffill')
            
            # 如果还有NaN，用后向填充
            df_resampled = df_resampled.fillna(method='bfill')
            
            # 重置索引
            df_resampled = df_resampled.reset_index()
            
            log_info(f"Resampling completed. Shape: {df.shape} -> {df_resampled.shape}")
            return df_resampled
            
        except Exception as e:
            log_error(f"Resampling failed: {e}")
            return df
    
    def add_moving_average_features(self, df: pd.DataFrame, 
                                  window: int = 60) -> pd.DataFrame:
        """添加移动平均特征"""
        if not self.config.get('add_m60', False):
            return df
        
        log_info(f"Adding {window}-period moving average features...")
        
        enhanced_df = df.copy()
        numeric_cols = numerical_columns(enhanced_df, exclude_cols=[self.config.get('time_col')])
        
        added_features = 0
        for col in numeric_cols:
            if col in enhanced_df.columns:
                ma_col = f"{col}_m{window}"
                enhanced_df[ma_col] = enhanced_df[col].rolling(
                    window=window, min_periods=1
                ).mean()
                added_features += 1
        
        log_info(f"Added {added_features} moving average features")
        return enhanced_df
    
    def create_smooth_features(self, df: pd.DataFrame, 
                             smooth_window: int = None) -> pd.DataFrame:
        """创建平滑特征"""
        if smooth_window is None:
            smooth_window = self.config.get('smooth_window', 60)
        
        if smooth_window <= 1:
            return df
        
        log_info(f"Creating smooth features with window: {smooth_window}")
        
        smoothed_df = df.copy()
        numeric_cols = numerical_columns(smoothed_df, exclude_cols=[self.config.get('time_col')])
        
        for col in numeric_cols:
            if col in smoothed_df.columns:
                # 使用滑动平均平滑
                smoothed_df[col] = smoothed_df[col].rolling(
                    window=smooth_window, min_periods=1, center=True
                ).mean()
        
        return smoothed_df
    
    def validate_processed_data(self, df: pd.DataFrame) -> bool:
        """验证处理后的数据"""
        log_info("Validating processed data...")
        
        # 检查基本要求
        if df.empty:
            log_error("Processed data is empty")
            return False
        
        # 检查数值列
        numeric_cols = numerical_columns(df, exclude_cols=[self.config.get('time_col')])
        if len(numeric_cols) == 0:
            log_error("No numeric columns found in processed data")
            return False
        
        # 检查关键特征列的可用性
        feature_cols = Config.get_available_features(df.columns)
        if len(feature_cols) == 0:
            log_error("No feature columns available")
            return False
        
        # 检查目标列的可用性
        y_candidates_econ = Config.FEATURE_COLUMNS['y_candidates_econ']
        y_candidates_sh = Config.FEATURE_COLUMNS['y_candidates_sh']
        
        available_econ = [col for col in y_candidates_econ if col in df.columns]
        available_sh = [col for col in y_candidates_sh if col in df.columns]
        
        if not available_econ and not available_sh:
            log_error("No target columns available for CF construction")
            return False
        
        log_info(f"Data validation passed. Available features: {len(feature_cols)}")
        log_info(f"Available econ targets: {len(available_econ)}")
        log_info(f"Available sh targets: {len(available_sh)}")
        
        return True
    
    def process(self, file_path: str, time_col: str = None, 
               downsample: str = None) -> pd.DataFrame:
        """执行完整的数据处理流程"""
        log_info("Starting data processing pipeline...")
        
        try:
            # 1. 加载数据
            df = self.load_data(file_path, time_col)
            
            # 2. 生成数据质量报告
            all_targets = (Config.FEATURE_COLUMNS['y_candidates_econ'] + 
                          Config.FEATURE_COLUMNS['y_candidates_sh'])
            self.quality_report = check_data_quality(df, all_targets)
            
            # 3. 数据清洗
            df = self.clean_data(df)
            
            # 4. 处理缺失值
            df = self.handle_missing_values(df, self.config.get('fillna_method', 'median'))
            
            # 5. 重采样（如果需要）
            if downsample is not None:
                df = self.resample_data(df, time_col, downsample)
            
            # 6. 添加移动平均特征
            df = self.add_moving_average_features(df, window=60)
            
            # 7. 验证处理后的数据
            if not self.validate_processed_data(df):
                raise ValueError("Data validation failed")
            
            self.processed_data = df
            log_info("Data processing pipeline completed successfully")
            return df
            
        except Exception as e:
            log_error(f"Data processing failed: {e}")
            raise
    
    def get_quality_report(self) -> Optional[Dict]:
        """获取数据质量报告"""
        return self.quality_report
    
    def get_feature_summary(self, df: pd.DataFrame = None) -> Dict:
        """获取特征摘要"""
        if df is None:
            df = self.processed_data
        
        if df is None:
            return {}
        
        numeric_cols = numerical_columns(df, exclude_cols=[self.config.get('time_col')])
        
        summary = {
            'total_samples': len(df),
            'total_features': len(numeric_cols),
            'available_feature_cols': Config.get_available_features(df.columns),
            'available_econ_targets': [col for col in Config.FEATURE_COLUMNS['y_candidates_econ'] 
                                     if col in df.columns],
            'available_sh_targets': [col for col in Config.FEATURE_COLUMNS['y_candidates_sh'] 
                                   if col in df.columns],
            'time_range': None
        }
        
        # 时间范围
        time_col = self.config.get('time_col')
        if time_col and time_col in df.columns:
            summary['time_range'] = {
                'start': str(df[time_col].min()),
                'end': str(df[time_col].max()),
                'duration_hours': (df[time_col].max() - df[time_col].min()).total_seconds() / 3600
            }
        
        return summary
