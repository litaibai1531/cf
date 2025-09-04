"""
监督学习模块
实现多步前视预测的特征构造和模型训练
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from config import Config
from utils import log_info, log_error, calculate_metrics, split_train_test

class SupervisedLearner:
    """监督学习器"""
    
    def __init__(self, config: Dict = None):
        """初始化监督学习器"""
        self.config = config if config else Config.MODEL_CONFIG
        self.data_config = Config.DATA_CONFIG
        self.lookback = self.config.get('lookback', 120)
        self.horizon = self.config.get('horizon', 30)
        self.stride = self.config.get('stride', 3)
        
        # 训练好的模型
        self.model = None
        self.feature_columns = None
        self.target_columns = None
        
        # 训练数据统计
        self.training_stats = {}
        self.feature_columns = []
        self.target_columns = []
        
        # 训练数据统计
        self.train_stats = {}
        self.feature_importance = {}
        
        # 模型参数
        self.lookback = self.config.get('lookback', 120)
        self.horizon = self.config.get('horizon', 30)
        self.stride = self.config.get('stride', 3)
    
    def create_lagged_features(self, df: pd.DataFrame, 
                             cf_cols: List[str]) -> pd.DataFrame:
        """创建滞后特征"""
        log_info(f"Creating lagged features with lookback={self.lookback}")
        
        lagged_data = {}
        
        # 为每个CF列创建滞后特征
        for col in cf_cols:
            if col in df.columns:
                for lag in range(1, self.lookback + 1):
                    lag_col = f"{col}_lag_{lag}"
                    lagged_data[lag_col] = df[col].shift(lag)
        
        lagged_df = pd.DataFrame(lagged_data, index=df.index)
        log_info(f"Created {len(lagged_data)} lagged features")
        
        return lagged_df
    
    def create_auxiliary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建辅助特征（当前工况特征）"""
        log_info("Creating auxiliary features from current operational conditions")
        
        # 获取可用的工况特征
        available_features = Config.get_available_features(df.columns)
        
        aux_features = {}
        
        # 直接使用当前时刻的工况特征
        for col in available_features:
            if col in df.columns:
                aux_features[f"{col}_current"] = df[col]
        
        # 添加移动平均特征（如果配置了）
        if self.data_config.get('add_m60', False):
            for col in available_features:
                if col in df.columns:
                    ma_col = f"{col}_m60_current"
                    aux_features[ma_col] = df[col].rolling(
                        window=60, min_periods=1
                    ).mean()
        
        aux_df = pd.DataFrame(aux_features, index=df.index)
        log_info(f"Created {len(aux_features)} auxiliary features")
        
        return aux_df
    
    def create_target_sequences(self, df: pd.DataFrame, 
                              cf_cols: List[str]) -> pd.DataFrame:
        """创建目标序列（未来H步的CF值）"""
        log_info(f"Creating target sequences with horizon={self.horizon}")
        
        target_data = {}
        
        # 为每个CF列创建未来序列
        for col in cf_cols:
            if col in df.columns:
                for h in range(1, self.horizon + 1):
                    target_col = f"{col}_future_{h}"
                    target_data[target_col] = df[col].shift(-h)
        
        target_df = pd.DataFrame(target_data, index=df.index)
        log_info(f"Created {len(target_data)} target features")
        
        return target_df
    
    def create_supervised_dataset(self, df: pd.DataFrame, 
                                cf_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """创建监督学习数据集"""
        log_info("Creating supervised learning dataset...")
        
        # 1. 创建滞后特征（从df中提取CF列）
        lagged_features = self.create_lagged_features(df, cf_cols)
        
        # 2. 创建辅助特征（从原始数据中）
        aux_features = self.create_auxiliary_features(df)
        
        # 3. 创建目标序列（从df中提取CF列）
        targets = self.create_target_sequences(df, cf_cols)
        
        # 4. 合并特征
        X = pd.concat([lagged_features, aux_features], axis=1)
        y = targets
        
        # 5. 删除无效样本（由于滞后和前瞻导致的NaN）
        # 保留从lookback到len(df)-horizon的样本
        valid_start = self.lookback
        valid_end = len(df) - self.horizon
        
        if valid_end <= valid_start:
            raise ValueError(f"Insufficient data for supervised learning. "
                           f"Need at least {self.lookback + self.horizon} samples, "
                           f"but got {len(df)}")
        
        X_valid = X.iloc[valid_start:valid_end]
        y_valid = y.iloc[valid_start:valid_end]
        
        # 6. 按步长采样
        if self.stride > 1:
            indices = np.arange(0, len(X_valid), self.stride)
            X_valid = X_valid.iloc[indices]
            y_valid = y_valid.iloc[indices]
        
        # 7. 删除含有NaN的行
        before_dropna = len(X_valid)
        combined = pd.concat([X_valid, y_valid], axis=1)
        combined_clean = combined.dropna()
        
        if len(combined_clean) == 0:
            raise ValueError("No valid samples after removing NaN values")
        
        X_clean = combined_clean[X_valid.columns]
        y_clean = combined_clean[y_valid.columns]
        
        log_info(f"Supervised dataset created: {before_dropna} -> {len(X_clean)} samples "
                f"({len(X_clean.columns)} features, {len(y_clean.columns)} targets)")
        
        return X_clean, y_clean
    
    def create_model(self) -> Any:
        """创建监督学习模型"""
        model_type = self.config.get('supervisor_model', 'extra_trees')
        params = self.config.get('supervisor_params', {}).copy()
        
        if model_type == 'extra_trees':
            from sklearn.ensemble import ExtraTreesRegressor
            return ExtraTreesRegressor(**params)
        elif model_type == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**params)
        elif model_type == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingRegressor
            return GradientBoostingRegressor(**params)
        elif model_type == 'multi_output':
            from sklearn.multioutput import MultiOutputRegressor
            from sklearn.ensemble import ExtraTreesRegressor
            base_estimator = ExtraTreesRegressor(**params)
            return MultiOutputRegressor(base_estimator)
        else:
            # 默认使用ExtraTreesRegressor
            from sklearn.ensemble import ExtraTreesRegressor
            return ExtraTreesRegressor(**params)
    
    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """训练监督学习模型"""
        log_info("Training supervised learning model...")
        
        # 分割训练测试集
        test_ratio = self.config.get('test_ratio', 0.2)
        X_train, X_test = split_train_test(X, test_ratio)
        y_train, y_test = split_train_test(y, test_ratio)
        
        log_info(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        
        # 创建并训练模型
        self.model = self.create_model()
        self.model.fit(X_train, y_train)
        
        # 保存特征和目标列名
        self.feature_columns = X.columns.tolist()
        self.target_columns = y.columns.tolist()
        
        # 预测
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # 计算指标
        train_metrics = self.calculate_step_wise_metrics(y_train.values, y_train_pred)
        test_metrics = self.calculate_step_wise_metrics(y_test.values, y_test_pred)
        
        # 计算特征重要性
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = dict(zip(
                self.feature_columns, 
                self.model.feature_importances_
            ))
        
        # 保存训练统计
        self.train_stats = {
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'n_features': len(self.feature_columns),
            'n_targets': len(self.target_columns),
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }
        
        log_info("Supervised learning model training completed")
        log_info(f"Test MAE: {test_metrics['overall_mae']:.4f}, "
                f"Test RMSE: {test_metrics['overall_rmse']:.4f}")
        
        return self.train_stats
    
    def calculate_step_wise_metrics(self, y_true: np.ndarray, 
                                  y_pred: np.ndarray) -> Dict[str, Any]:
        """计算按步长的指标"""
        metrics = {
            'overall_mae': np.nan,
            'overall_rmse': np.nan,
            'step_mae': {},
            'step_rmse': {},
            'target_mae': {},
            'target_rmse': {}
        }
        
        # 整体指标
        overall_metrics = calculate_metrics(y_true.flatten(), y_pred.flatten())
        metrics['overall_mae'] = overall_metrics['mae']
        metrics['overall_rmse'] = overall_metrics['rmse']
        
        # 按目标列计算指标
        n_targets = len(self.target_columns)
        cf_econ_indices = [i for i, col in enumerate(self.target_columns) 
                          if 'CF_econ' in col]
        cf_sh_indices = [i for i, col in enumerate(self.target_columns) 
                        if 'CF_sh' in col]
        
        if cf_econ_indices:
            econ_true = y_true[:, cf_econ_indices].flatten()
            econ_pred = y_pred[:, cf_econ_indices].flatten()
            econ_metrics = calculate_metrics(econ_true, econ_pred)
            metrics['target_mae']['CF_econ'] = econ_metrics['mae']
            metrics['target_rmse']['CF_econ'] = econ_metrics['rmse']
        
        if cf_sh_indices:
            sh_true = y_true[:, cf_sh_indices].flatten()
            sh_pred = y_pred[:, cf_sh_indices].flatten()
            sh_metrics = calculate_metrics(sh_true, sh_pred)
            metrics['target_mae']['CF_sh'] = sh_metrics['mae']
            metrics['target_rmse']['CF_sh'] = sh_metrics['rmse']
        
        # 按步长计算指标
        for h in range(1, self.horizon + 1):
            step_indices_econ = [i for i, col in enumerate(self.target_columns) 
                               if f'_future_{h}' in col and 'CF_econ' in col]
            step_indices_sh = [i for i, col in enumerate(self.target_columns) 
                             if f'_future_{h}' in col and 'CF_sh' in col]
            
            step_indices = step_indices_econ + step_indices_sh
            
            if step_indices:
                step_true = y_true[:, step_indices].flatten()
                step_pred = y_pred[:, step_indices].flatten()
                step_metrics = calculate_metrics(step_true, step_pred)
                metrics['step_mae'][h] = step_metrics['mae']
                metrics['step_rmse'][h] = step_metrics['rmse']
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """使用训练好的模型进行预测"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # 确保特征列一致
        if list(X.columns) != self.feature_columns:
            log_info("Reordering features to match training data")
            X = X[self.feature_columns]
        
        # 预测
        y_pred = self.model.predict(X)
        
        # 转换为DataFrame
        pred_df = pd.DataFrame(y_pred, columns=self.target_columns, index=X.index)
        
        return pred_df
    
    def predict_multi_step(self, df: pd.DataFrame, cf_cols: List[str], 
                         start_idx: int = None) -> Dict[str, Any]:
        """多步预测（从指定位置开始）"""
        if start_idx is None:
            start_idx = self.lookback
        
        # 创建特征
        lagged_features = self.create_lagged_features(df, cf_cols)
        aux_features = self.create_auxiliary_features(df)
        X = pd.concat([lagged_features, aux_features], axis=1)
        
        # 选择预测起始点
        X_pred = X.iloc[[start_idx]]
        
        # 预测
        pred_df = self.predict(X_pred)
        
        # 解析预测结果
        predictions = {}
        for col in cf_cols:
            col_preds = []
            for h in range(1, self.horizon + 1):
                pred_col = f"{col}_future_{h}"
                if pred_col in pred_df.columns:
                    col_preds.append(pred_df[pred_col].iloc[0])
                else:
                    col_preds.append(np.nan)
            predictions[col] = col_preds
        
        return {
            'predictions': predictions,
            'start_index': start_idx,
            'horizon': self.horizon
        }
    
    def save_model(self, file_path: str) -> None:
        """保存模型"""
        from utils import save_model
        
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns,
            'target_columns': self.target_columns,
            'config': self.config,
            'train_stats': self.train_stats,
            'feature_importance': self.feature_importance
        }
        
        save_model(model_data, file_path)
        log_info(f"Supervised model saved to {file_path}")
    
    def load_model(self, file_path: str) -> None:
        """加载模型"""
        from utils import load_model
        
        model_data = load_model(file_path)
        
        self.model = model_data['model']
        self.feature_columns = model_data['feature_columns']
        self.target_columns = model_data['target_columns']
        self.config = model_data.get('config', self.config)
        self.train_stats = model_data.get('train_stats', {})
        self.feature_importance = model_data.get('feature_importance', {})
        
        log_info(f"Supervised model loaded from {file_path}")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """获取模型摘要"""
        if self.model is None:
            return {'status': 'not_trained'}
        
        summary = {
            'status': 'trained',
            'n_features': len(self.feature_columns),
            'n_targets': len(self.target_columns),
            'lookback': self.lookback,
            'horizon': self.horizon,
            'stride': self.stride,
            'train_stats': self.train_stats
        }
        
        return summary
