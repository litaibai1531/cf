# CF预测系统

基于锅炉受热面积灰/清洁因子(CF)的多步前视预测系统，用于预测CF值并自动检测吹灰需求。

## 系统功能

1. **数据预处理**: 数据清洗、数值化、重采样、特征工程
2. **CF构造**: 基于残差法构造省煤器和过热器的清洁因子
3. **多步预测**: 使用历史CF和工况特征预测未来30步的CF值
4. **吹灰检测**: 自动识别吹灰事件
5. **可视化**: 生成训练精度图和预测对比图

## 项目结构

```
cf_prediction_system/
├── config.py              # 系统配置文件
├── utils.py               # 通用工具函数
├── train.py               # 训练主程序
├── infer.py               # 推理主程序
├── modules/               # 核心模块
│   ├── __init__.py
│   ├── data_processing.py    # 数据预处理模块
│   ├── cf_constructor.py     # CF构造模块
│   ├── supervisor.py         # 监督学习模块
│   ├── visualization.py      # 可视化模块
│   └── blowing_detector.py   # 吹灰检测模块
├── results/               # 训练结果输出目录
├── models/                # 模型保存目录
└── README.md              # 说明文档
```

## 安装依赖

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

## 使用方法

### 1. 训练模型

```bash
python train.py --data_file ../xinan_completed_data.csv --output_dir ./results --time_col date --downsample none --lookback 120 --horizon 30 --stride 3 --n_estimators 200 --add_m60 --detect_blowing
```

参数说明：
- `--data_file`: 训练数据文件路径
- `--output_dir`: 结果输出目录
- `--time_col`: 时间列名称（默认为'date'）
- `--downsample`: 重采样频率（'none'表示不重采样）
- `--lookback`: 历史窗口长度（默认120）
- `--horizon`: 预测步长（默认30）
- `--stride`: 采样步长（默认3）
- `--n_estimators`: 树的数量（默认200）
- `--add_m60`: 添加60分钟移动平均特征
- `--detect_blowing`: 启用吹灰检测

### 2. 推理预测

```bash
python infer.py --data_file ../xinan_completed_data.csv --bundle_dir ./results/train_20241201_143000/bundle --output_dir ./predictions --viz_h 1 --detect_blowing
```

参数说明：
- `--data_file`: 推理数据文件路径
- `--bundle_dir`: 训练好的模型包路径
- `--output_dir`: 预测结果输出目录
- `--viz_h`: 可视化的预测步长
- `--detect_blowing`: 启用吹灰检测

## 输出文件

### 训练阶段输出：
- `viz_train_accuracy.png`: 训练精度图（每步MAE曲线）
- `cf_construction_diagnosis.png`: CF构造诊断图
- `cf_timeseries.csv`: CF时间序列数据
- `training_results.json`: 完整训练结果
- `bundle/`: 模型打包目录（用于推理）

### 推理阶段输出：
- `viz_infer_true_pred_h1.png`: 第1步预测对比图
- `predictions.csv`: 详细预测结果
- `cf_timeseries_plot.png`: CF时间序列可视化
- `inference_results.json`: 完整推理结果

## 核心算法

### CF构造方法（残差法）
1. 选择目标变量（温度测点）
2. 训练基线模型（ExtraTreesRegressor）预测"干净"状态下的温度
3. 计算实际值与预测值的残差
4. 基于残差分位数构造清洁因子（0-1区间）
5. 平滑处理得到最终的CF序列

### 多步预测方法
1. 构造滞后特征（过去120步的CF值）
2. 添加当前工况特征（流量、温度、压力等）
3. 训练多输出回归模型预测未来30步CF值
4. 使用ExtraTreesRegressor作为基础模型

### 吹灰检测方法
1. 检测CF快速下降信号
2. 结合温度和流量变化辅助信号
3. 根据持续时间和间隔过滤事件
4. 输出吹灰事件列表和统计信息

## 数据要求

- 时间序列数据，包含温度、流量、压力等工况变量
- 建议数据长度：至少10000个样本点
- 关键测点：TE_8319A/B（省煤器温度）、TE_8332A（过热器温度）等
- 数据格式：CSV或XLSX，包含时间列

## 配置说明

主要配置在`config.py`中：
- `DATA_CONFIG`: 数据处理相关配置
- `MODEL_CONFIG`: 模型训练相关配置
- `FEATURE_COLUMNS`: 特征列定义
- `BLOWING_CONFIG`: 吹灰检测配置
- `VIZ_CONFIG`: 可视化配置

## 注意事项

1. 首次运行需要安装所有依赖包
2. 训练数据应包含足够的历史信息（建议>5000样本）
3. 如果没有时间戳，设置`--downsample none`
4. 模型训练时间取决于数据量和计算资源
5. 推理时必须使用训练时生成的bundle目录

## 故障排除

1. **导入错误**: 确保已安装所有依赖包
2. **内存不足**: 减少`lookback`和`horizon`参数
3. **CF构造失败**: 检查目标列是否存在且数据质量良好
4. **预测精度差**: 增加`n_estimators`或调整特征选择

## 技术支持

如遇问题，请检查：
1. 数据格式和列名是否正确
2. 配置参数是否合理
3. 输出日志中的错误信息
4. 诊断文件中的数据质量报告
