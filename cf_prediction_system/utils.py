"""
通用工具函数模块
"""
import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

def ensure_dir(dir_path: str) -> None:
    """确保目录存在"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def save_json(data: Dict, file_path: str) -> None:
    """保存JSON文件"""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_json(file_path: str) -> Dict:
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_model(model: Any, file_path: str) -> None:
    """保存模型文件"""
    ensure_dir(os.path.dirname(file_path))
    joblib.dump(model, file_path)

def load_model(file_path: str) -> Any:
    """加载模型文件"""
    return joblib.load(file_path)

def get_timestamp() -> str:
    """获取当前时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def numerical_columns(df: pd.DataFrame, exclude_cols: List[str] = None) -> List[str]:
    """获取数值型列"""
    if exclude_cols is None:
        exclude_cols = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col not in exclude_cols]

def check_data_quality(df: pd.DataFrame, target_cols: List[str]) -> Dict[str, Any]:
    """检查数据质量"""
    quality_report = {
        'total_rows': len(df),
        'missing_ratios': {},
        'data_types': {},
        'target_availability': {}
    }
    
    # 检查缺失值比例
    for col in df.columns:
        missing_ratio = df[col].isnull().sum() / len(df)
        quality_report['missing_ratios'][col] = missing_ratio
        quality_report['data_types'][col] = str(df[col].dtype)
    
    # 检查目标列可用性
    for col in target_cols:
        if col in df.columns:
            non_null_count = df[col].notnull().sum()
            quality_report['target_availability'][col] = {
                'available': True,
                'non_null_count': non_null_count,
                'non_null_ratio': non_null_count / len(df)
            }
        else:
            quality_report['target_availability'][col] = {
                'available': False,
                'non_null_count': 0,
                'non_null_ratio': 0.0
            }
    
    return quality_report

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算回归指标"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    
    # 过滤掉NaN值
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {'mae': np.nan, 'rmse': np.nan, 'mape': np.nan, 'r2': np.nan}
    
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    
    # 计算MAPE（避免除零）
    mask_nonzero = y_true_clean != 0
    if mask_nonzero.sum() > 0:
        mape = np.mean(np.abs((y_true_clean[mask_nonzero] - y_pred_clean[mask_nonzero]) / y_true_clean[mask_nonzero])) * 100
    else:
        mape = np.nan
    
    # 计算R²
    ss_res = np.sum((y_true_clean - y_pred_clean) ** 2)
    ss_tot = np.sum((y_true_clean - np.mean(y_true_clean)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'r2': r2
    }

def create_lagged_features(series: pd.Series, lags: List[int]) -> pd.DataFrame:
    """创建滞后特征"""
    lagged_data = {}
    for lag in lags:
        lagged_data[f'{series.name}_lag_{lag}'] = series.shift(lag)
    return pd.DataFrame(lagged_data)

def moving_average(series: pd.Series, window: int) -> pd.Series:
    """计算移动平均"""
    return series.rolling(window=window, min_periods=1).mean()

def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """使用IQR方法检测异常值"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    return (series < lower_bound) | (series > upper_bound)

def normalize_series(series: pd.Series, method: str = 'minmax') -> Tuple[pd.Series, Dict]:
    """标准化序列"""
    if method == 'minmax':
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            normalized = pd.Series(0.5, index=series.index)
            params = {'min': min_val, 'max': max_val, 'range': 0}
        else:
            normalized = (series - min_val) / (max_val - min_val)
            params = {'min': min_val, 'max': max_val, 'range': max_val - min_val}
    elif method == 'zscore':
        mean_val = series.mean()
        std_val = series.std()
        if std_val == 0:
            normalized = pd.Series(0, index=series.index)
            params = {'mean': mean_val, 'std': 0}
        else:
            normalized = (series - mean_val) / std_val
            params = {'mean': mean_val, 'std': std_val}
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized, params

def robust_quantile(series: pd.Series, q: float, min_samples: int = 100) -> float:
    """鲁棒的分位数计算"""
    clean_series = series.dropna()
    if len(clean_series) < min_samples:
        print(f"Warning: Only {len(clean_series)} samples available for quantile calculation")
    
    if len(clean_series) == 0:
        return np.nan
    
    return clean_series.quantile(q)

def validate_columns(df: pd.DataFrame, required_cols: List[str], 
                    optional_cols: List[str] = None) -> Tuple[List[str], List[str]]:
    """验证数据框列"""
    if optional_cols is None:
        optional_cols = []
    
    available_required = [col for col in required_cols if col in df.columns]
    missing_required = [col for col in required_cols if col not in df.columns]
    
    available_optional = [col for col in optional_cols if col in df.columns]
    
    if missing_required:
        print(f"Warning: Missing required columns: {missing_required}")
    
    return available_required + available_optional, missing_required

def split_train_test(df: pd.DataFrame, test_ratio: float = 0.2, 
                    time_col: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """分割训练测试集"""
    if time_col and time_col in df.columns:
        # 按时间顺序分割
        df_sorted = df.sort_values(time_col)
        split_idx = int(len(df_sorted) * (1 - test_ratio))
        train_df = df_sorted.iloc[:split_idx].copy()
        test_df = df_sorted.iloc[split_idx:].copy()
    else:
        # 随机分割
        split_idx = int(len(df) * (1 - test_ratio))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
    
    return train_df, test_df

def log_info(message: str, timestamp: bool = True) -> None:
    """记录信息日志"""
    if timestamp:
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{time_str}] {message}")
    else:
        print(message)

def log_error(message: str, timestamp: bool = True) -> None:
    """记录错误日志"""
    if timestamp:
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{time_str}] ERROR: {message}")
    else:
        print(f"ERROR: {message}")

def create_bundle_structure(bundle_dir: str) -> Dict[str, str]:
    """创建模型打包目录结构"""
    ensure_dir(bundle_dir)
    
    paths = {
        'bundle_dir': bundle_dir,
        'models_dir': os.path.join(bundle_dir, 'models'),
        'meta_file': os.path.join(bundle_dir, 'meta.json'),
        'metrics_file': os.path.join(bundle_dir, 'metrics.json'),
        'diagnosis_dir': os.path.join(bundle_dir, 'diagnosis')
    }
    
    for path in [paths['models_dir'], paths['diagnosis_dir']]:
        ensure_dir(path)
    
    return paths
