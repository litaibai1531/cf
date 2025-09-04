#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时间序列专用CF预测系统
使用LSTM和时间序列特征工程
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
rcParams['font.sans-serif'] = ['DejaVu Sans']  # 改用通用字体
rcParams['axes.unicode_minus'] = False

# 添加模块路径
sys.path.append(os.path.dirname(__file__))

from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor  
from config import Config
from utils import ensure_dir, save_json

def create_time_series_features(df, cf_cols, window_sizes=[12, 24, 60]):
    """创建时间序列特征"""
    features_df = df[cf_cols].copy()
    
    for col in cf_cols:
        # 1. 滞后特征 (短期)
        for lag in [1, 2, 3, 6, 12]:
            features_df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        # 2. 移动平均特征 (捕捉趋势)
        for window in window_sizes:
            features_df[f'{col}_ma_{window}'] = df[col].rolling(window=window).mean()
            features_df[f'{col}_std_{window}'] = df[col].rolling(window=window).std()
        
        # 3. 趋势特征
        features_df[f'{col}_diff_1'] = df[col].diff(1)  # 一阶差分
        features_df[f'{col}_diff_12'] = df[col].diff(12)  # 12步差分
        
        # 4. 周期性特征 (积灰-吹灰周期)
        features_df[f'{col}_cycle_sin'] = np.sin(2 * np.pi * np.arange(len(df)) / 60)  # 60步周期
        features_df[f'{col}_cycle_cos'] = np.cos(2 * np.pi * np.arange(len(df)) / 60)
        
        # 5. 变化率特征
        features_df[f'{col}_change_rate'] = df[col].pct_change(periods=6)
        
        # 6. 相对位置特征 (在窗口内的位置)
        for window in [24, 60]:
            rolling_min = df[col].rolling(window=window).min()
            rolling_max = df[col].rolling(window=window).max()
            features_df[f'{col}_relative_pos_{window}'] = (df[col] - rolling_min) / (rolling_max - rolling_min + 1e-8)
    
    return features_df

def create_sequences(data, feature_cols, target_cols, lookback=60, horizon=12):
    """创建时间序列序列数据"""
    X, y = [], []
    
    for i in range(lookback, len(data) - horizon + 1):
        # 特征序列 (过去lookback步)
        X_seq = data[feature_cols].iloc[i-lookback:i].values
        
        # 目标序列 (未来horizon步)
        y_seq = data[target_cols].iloc[i:i+horizon].values
        
        X.append(X_seq)
        y.append(y_seq)
    
    return np.array(X), np.array(y)

def build_lstm_model(X_shape, y_shape):
    """构建LSTM模型"""
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(X_shape[1], X_shape[2])),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(y_shape[1] * y_shape[2], activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        return model, callbacks
        
    except ImportError:
        print("⚠️ TensorFlow not available, using alternative approach")
        return None, None

def build_traditional_model(X_train_flat, y_train_flat):
    """构建传统机器学习模型作为备选"""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor
    
    print("🔄 使用随机森林多输出回归模型")
    base_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model = MultiOutputRegressor(base_model)
    model.fit(X_train_flat, y_train_flat)
    
    return model

def time_series_predict_pipeline():
    """时间序列专用预测流程"""
    print("=== 🕒 时间序列CF预测系统 ===\n")
    
    # 1. 读取和预处理数据
    print("1. 数据预处理...")
    data_file = "../xinan_completed_data.csv"
    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在 {data_file}")
        return
    
    df = pd.read_csv(data_file)
    
    # 整体预处理
    data_config = Config.DATA_CONFIG
    processor = DataProcessor(data_config)
    cf_constructor = CFConstructor(data_config)
    
    df_processed = processor.clean_data(df)
    df_processed = processor.add_moving_average_features(df_processed)
    
    # 构造CF
    cf_econ, _ = cf_constructor.construct_cf_econ(df_processed)
    cf_sh, _ = cf_constructor.construct_cf_sh(df_processed)
    
    cf_data = pd.DataFrame({
        'CF_econ': cf_econ,
        'CF_sh': cf_sh
    })
    
    print(f"CF数据维度: {cf_data.shape}")
    print(f"CF_econ范围: [{cf_econ.min():.3f}, {cf_econ.max():.3f}]")
    print(f"CF_sh范围: [{cf_sh.min():.3f}, {cf_sh.max():.3f}]")
    
    # 2. 创建时间序列特征
    print("\n2. 创建时间序列特征...")
    ts_features = create_time_series_features(cf_data, ['CF_econ', 'CF_sh'])
    
    # 删除NaN
    ts_features = ts_features.dropna()
    print(f"特征工程后维度: {ts_features.shape}")
    print(f"创建了 {ts_features.shape[1] - 2} 个时间序列特征")
    
    # 3. 数据标准化
    print("\n3. 数据标准化...")
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    feature_cols = [col for col in ts_features.columns if col not in ['CF_econ', 'CF_sh']]
    target_cols = ['CF_econ', 'CF_sh']
    
    # 标准化特征
    ts_features_scaled = ts_features.copy()
    ts_features_scaled[feature_cols] = scaler_X.fit_transform(ts_features[feature_cols])
    ts_features_scaled[target_cols] = scaler_y.fit_transform(ts_features[target_cols])
    
    # 4. 创建序列数据
    print("\n4. 创建序列数据...")
    lookback = 60  # 使用过去60步预测
    horizon = 12   # 预测未来12步
    
    X, y = create_sequences(
        ts_features_scaled, 
        feature_cols, 
        target_cols,
        lookback=lookback, 
        horizon=horizon
    )
    
    print(f"序列数据形状: X={X.shape}, y={y.shape}")
    
    # 5. 数据划分
    print("\n5. 数据划分...")
    split_point = int(len(X) * 0.8)
    
    X_train, X_test = X[:split_point], X[split_point:]
    y_train, y_test = y[:split_point], y[split_point:]
    
    print(f"训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")
    
    # 6. 模型训练
    print("\n6. 模型训练...")
    
    # 尝试LSTM
    model, callbacks = build_lstm_model(X_train.shape, y_train.shape)
    
    if model is not None:
        print("🚀 使用LSTM模型")
        # 重塑y用于LSTM
        y_train_lstm = y_train.reshape(y_train.shape[0], -1)
        y_test_lstm = y_test.reshape(y_test.shape[0], -1)
        
        # 训练LSTM
        history = model.fit(
            X_train, y_train_lstm,
            validation_data=(X_test, y_test_lstm),
            epochs=50,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # 预测
        y_pred_lstm = model.predict(X_test)
        y_pred = y_pred_lstm.reshape(y_test.shape)
        
    else:
        print("🔄 使用传统模型")
        # 展平数据用于传统模型
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        y_train_flat = y_train.reshape(y_train.shape[0], -1)
        
        # 训练传统模型
        model = build_traditional_model(X_train_flat, y_train_flat)
        
        # 预测
        y_pred_flat = model.predict(X_test_flat)
        y_pred = y_pred_flat.reshape(y_test.shape)
    
    # 7. 反标准化预测结果
    print("\n7. 评估预测结果...")
    
    # 反标准化
    y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 2)).reshape(y_test.shape)
    y_pred_original = scaler_y.inverse_transform(y_pred.reshape(-1, 2)).reshape(y_pred.shape)
    
    # 计算指标
    results = []
    for i in range(horizon):
        for j, col in enumerate(target_cols):
            actual = y_test_original[:, i, j]
            predicted = y_pred_original[:, i, j]
            
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mean_squared_error(actual, predicted))
            r2 = r2_score(actual, predicted)
            
            results.append({
                'step': i + 1,
                'variable': col,
                'mae': mae,
                'rmse': rmse,
                'r2': r2
            })
    
    # 8. 可视化结果
    print("\n8. 生成可视化结果...")
    create_time_series_visualization(y_test_original, y_pred_original, target_cols, horizon)
    
    # 输出性能总结
    print("\n📊 时间序列预测性能:")
    for col in target_cols:
        col_results = [r for r in results if r['variable'] == col]
        avg_mae = np.mean([r['mae'] for r in col_results])
        avg_rmse = np.mean([r['rmse'] for r in col_results])
        avg_r2 = np.mean([r['r2'] for r in col_results])
        
        print(f"  {col}:")
        print(f"    平均 MAE: {avg_mae:.4f}")
        print(f"    平均 RMSE: {avg_rmse:.4f}")
        print(f"    平均 R²: {avg_r2:.4f}")
    
    return results

def create_time_series_visualization(y_test, y_pred, target_cols, horizon):
    """创建时间序列预测可视化"""
    ensure_dir("time_series_results")
    
    # 选择前100个样本进行可视化
    n_samples = min(100, y_test.shape[0])
    
    # 创建多步预测对比图
    fig, axes = plt.subplots(len(target_cols), 1, figsize=(16, 8 * len(target_cols)))
    if len(target_cols) == 1:
        axes = [axes]
    
    for idx, col in enumerate(target_cols):
        ax = axes[idx]
        
        # 显示多个预测步长
        steps_to_show = [1, 6, 12] if horizon >= 12 else [1, horizon//2, horizon]
        colors = ['blue', 'green', 'red']
        
        for step_idx, step in enumerate(steps_to_show):
            if step > horizon:
                continue
                
            actual = y_test[:n_samples, step-1, idx]
            predicted = y_pred[:n_samples, step-1, idx]
            
            x_axis = range(len(actual))
            
            if step_idx == 0:
                ax.plot(x_axis, actual, 'k-', linewidth=2, alpha=0.7, label='实际值')
            
            ax.plot(x_axis, predicted, color=colors[step_idx], linestyle='--', 
                   linewidth=2, alpha=0.8, label=f'{step}步预测')
            
            # 计算该步长的指标
            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mean_squared_error(actual, predicted))
            r2 = r2_score(actual, predicted)
            
            # 添加性能文本
            ax.text(0.02, 0.98 - step_idx * 0.1, 
                   f'{step}步 - MAE: {mae:.4f}, R²: {r2:.3f}',
                   transform=ax.transAxes, 
                   bbox=dict(boxstyle='round', facecolor=colors[step_idx], alpha=0.3),
                   fontsize=10)
        
        ax.set_title(f'{col} - 多步预测对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('样本序号')
        ax.set_ylabel('CF值')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = "time_series_results/time_series_prediction.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 时间序列预测图已保存: {plot_file}")

if __name__ == "__main__":
    try:
        results = time_series_predict_pipeline()
        if results:
            print("\n🎉 时间序列预测完成！")
    except Exception as e:
        print(f"❌ 时间序列预测出错: {e}")
        import traceback
        traceback.print_exc()
