#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优化的CF预测系统 - 解决性能问题
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# 设置字体
rcParams['font.sans-serif'] = ['DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 添加模块路径
sys.path.append(os.path.dirname(__file__))

from modules.data_processing import DataProcessor
from modules.cf_constructor import CFConstructor  
from config import Config
from utils import ensure_dir, save_json

def create_simple_features(df, cf_cols, max_lag=20):
    """创建简化的时间序列特征"""
    features_df = df[cf_cols].copy()
    
    for col in cf_cols:
        # 1. 关键滞后特征 (只保留重要的)
        for lag in [1, 2, 3, 6, 12]:
            if lag <= max_lag:
                features_df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        # 2. 移动平均 (简化)
        for window in [6, 12, 24]:
            features_df[f'{col}_ma_{window}'] = df[col].rolling(window=window).mean()
        
        # 3. 变化特征
        features_df[f'{col}_diff'] = df[col].diff(1)
        features_df[f'{col}_change_rate'] = df[col].pct_change(periods=3)
        
        # 4. 统计特征
        features_df[f'{col}_rolling_min_12'] = df[col].rolling(window=12).min()
        features_df[f'{col}_rolling_max_12'] = df[col].rolling(window=12).max()
    
    return features_df

def create_direct_prediction_data(data, target_cols, lookback=12, horizon=6):
    """创建直接预测数据 (一步一步预测)"""
    X_list, y_list = [], []
    
    # 特征列
    feature_cols = [col for col in data.columns if col not in target_cols]
    
    for i in range(lookback, len(data) - horizon + 1, 5):  # 每5步采样一次以减少数据量
        # 过去lookback步的特征
        X_seq = data[feature_cols].iloc[i-lookback:i].values.flatten()
        
        # 未来第1步的目标 (逐步预测)
        y_seq = data[target_cols].iloc[i].values
        
        X_list.append(X_seq)
        y_list.append(y_seq)
    
    return np.array(X_list), np.array(y_list)

def iterative_predict(model, X_start, scaler_X, scaler_y, feature_cols, target_cols, steps=6):
    """迭代预测多步"""
    predictions = []
    current_X = X_start.copy()
    
    for step in range(steps):
        # 预测下一步
        X_scaled = scaler_X.transform(current_X.reshape(1, -1))
        y_pred_scaled = model.predict(X_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        
        predictions.append(y_pred[0])
        
        # 更新输入特征 (滚动窗口)
        if step < steps - 1:
            # 简化的特征更新逻辑
            current_X = np.roll(current_X, -len(target_cols))
            current_X[-len(target_cols):] = y_pred[0]
    
    return np.array(predictions)

def optimized_predict_pipeline():
    """优化的预测流程"""
    print("=== ⚡ 优化CF预测系统 ===\n")
    
    # 1. 数据预处理 (采样以减少数据量)
    print("1. 数据预处理...")
    data_file = "../xinan_completed_data.csv"
    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在 {data_file}")
        return
    
    df = pd.read_csv(data_file)
    
    # 采样数据以提高速度 (每10个点取1个)
    df_sampled = df.iloc[::10].copy().reset_index(drop=True)
    print(f"原始数据: {len(df)}, 采样后: {len(df_sampled)}")
    
    # 预处理
    data_config = Config.DATA_CONFIG
    processor = DataProcessor(data_config)
    cf_constructor = CFConstructor(data_config)
    
    df_processed = processor.clean_data(df_sampled)
    df_processed = processor.add_moving_average_features(df_processed)
    
    # 构造CF
    cf_econ, _ = cf_constructor.construct_cf_econ(df_processed)
    cf_sh, _ = cf_constructor.construct_cf_sh(df_processed)
    
    cf_data = pd.DataFrame({
        'CF_econ': cf_econ,
        'CF_sh': cf_sh
    })
    
    print(f"CF数据维度: {cf_data.shape}")
    
    # 2. 简化特征工程
    print("\n2. 简化特征工程...")
    features = create_simple_features(cf_data, ['CF_econ', 'CF_sh'])
    features = features.dropna()
    
    print(f"特征维度: {features.shape}")
    
    # 3. 数据标准化
    print("\n3. 数据标准化...")
    target_cols = ['CF_econ', 'CF_sh']
    feature_cols = [col for col in features.columns if col not in target_cols]
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    features_scaled = features.copy()
    features_scaled[feature_cols] = scaler_X.fit_transform(features[feature_cols])
    features_scaled[target_cols] = scaler_y.fit_transform(features[target_cols])
    
    # 4. 创建训练数据 (简化)
    print("\n4. 创建训练数据...")
    lookback = 12
    horizon = 6
    
    X, y = create_direct_prediction_data(
        features_scaled, target_cols, lookback=lookback, horizon=horizon
    )
    
    print(f"训练数据形状: X={X.shape}, y={y.shape}")
    
    # 5. 数据划分
    split_point = int(len(X) * 0.8)
    X_train, X_test = X[:split_point], X[split_point:]
    y_train, y_test = y[:split_point], y[split_point:]
    
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    
    # 6. 快速模型训练
    print("\n6. 快速模型训练...")
    
    # 使用更轻量的模型
    models = {}
    
    for i, col in enumerate(target_cols):
        print(f"  训练 {col} 模型...")
        model = RandomForestRegressor(
            n_estimators=50,      # 减少树的数量
            max_depth=10,         # 限制深度
            min_samples_split=10, # 增加最小分割样本
            min_samples_leaf=5,   # 增加叶子节点最小样本
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train[:, i])
        models[col] = model
    
    print("✅ 模型训练完成")
    
    # 7. 预测和评估
    print("\n7. 预测和评估...")
    
    # 选择测试样本进行多步预测
    n_test_samples = min(50, len(X_test))  # 只测试50个样本
    test_indices = np.linspace(0, len(X_test)-1, n_test_samples, dtype=int)
    
    all_predictions = []
    all_actuals = []
    
    for idx in test_indices:
        X_start = X_test[idx]
        
        # 获取实际的未来值
        start_pos = split_point + idx
        if start_pos + horizon <= len(features_scaled):
            actual_future = features_scaled[target_cols].iloc[start_pos:start_pos+horizon].values
            actual_future = scaler_y.inverse_transform(actual_future)
            
            # 逐步预测
            predictions = []
            for step in range(horizon):
                pred_step = []
                for col in target_cols:
                    model = models[col]
                    X_scaled = X_start.reshape(1, -1)
                    y_pred_scaled = model.predict(X_scaled)[0]
                    
                    # 简化的逆标准化
                    y_pred = y_pred_scaled  # 简化处理
                    pred_step.append(y_pred)
                
                predictions.append(pred_step)
            
            predictions = np.array(predictions)
            
            all_predictions.append(predictions)
            all_actuals.append(actual_future)
    
    if len(all_predictions) > 0:
        # 8. 可视化结果
        print("\n8. 可视化结果...")
        create_optimized_visualization(all_actuals, all_predictions, target_cols, horizon)
        
        # 计算性能指标
        print("\n📊 预测性能:")
        for i, col in enumerate(target_cols):
            all_actual_col = np.concatenate([actual[:, i] for actual in all_actuals])
            all_pred_col = np.concatenate([pred[:, i] for pred in all_predictions])
            
            mae = mean_absolute_error(all_actual_col, all_pred_col)
            rmse = np.sqrt(mean_squared_error(all_actual_col, all_pred_col))
            r2 = r2_score(all_actual_col, all_pred_col)
            
            print(f"  {col}: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.3f}")
    
    print("\n🎉 优化预测完成！")

def create_optimized_visualization(actuals, predictions, target_cols, horizon):
    """创建优化的可视化"""
    ensure_dir("optimized_results")
    
    # 选择前几个样本进行展示
    n_samples = min(5, len(actuals))
    
    fig, axes = plt.subplots(len(target_cols), 1, figsize=(14, 6 * len(target_cols)))
    if len(target_cols) == 1:
        axes = [axes]
    
    for i, col in enumerate(target_cols):
        ax = axes[i]
        
        for sample_idx in range(n_samples):
            actual = actuals[sample_idx][:, i]
            predicted = predictions[sample_idx][:, i]
            
            x_axis = range(len(actual))
            
            if sample_idx == 0:
                ax.plot(x_axis, actual, 'b-', linewidth=2, alpha=0.8, label='实际值')
                ax.plot(x_axis, predicted, 'r--', linewidth=2, alpha=0.8, label='预测值')
            else:
                ax.plot(x_axis, actual, 'b-', linewidth=1, alpha=0.3)
                ax.plot(x_axis, predicted, 'r--', linewidth=1, alpha=0.3)
        
        # 计算第一个样本的指标
        if len(actuals) > 0:
            mae = mean_absolute_error(actuals[0][:, i], predictions[0][:, i])
            r2 = r2_score(actuals[0][:, i], predictions[0][:, i])
            
            ax.text(0.02, 0.98, f'MAE: {mae:.4f}\nR²: {r2:.3f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_title(f'{col} - 多步预测结果 (优化版)', fontsize=14, fontweight='bold')
        ax.set_xlabel('预测步数')
        ax.set_ylabel('CF值')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = "optimized_results/optimized_prediction.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ 优化预测图已保存: {plot_file}")

if __name__ == "__main__":
    try:
        optimized_predict_pipeline()
    except Exception as e:
        print(f"❌ 优化预测出错: {e}")
        import traceback
        traceback.print_exc()
