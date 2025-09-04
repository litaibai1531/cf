"""
配置文件 - 定义系统的所有配置参数
"""
import os

class Config:
    """系统配置类"""
    
    # 数据处理配置（针对高频采样数据优化）
    DATA_CONFIG = {
        # 时间列配置
        'time_col': 'date',  # 时间列名
        'downsample': '10S',  # 重采样间隔，建议对高频数据降采样到10秒
        
        # 数值化配置
        'fillna_method': 'median',  # 缺失值填充方法
        'smooth_window': 720,  # 平滑窗口大小（约1分钟，12*60=720个点）
        
        # CF构造配置
        'q_clean': 0.8,  # 清洁分位数阈值
        'cf_std_threshold': 1e-3,  # CF标准差阈值
        
        # 特征选择配置
        'add_m60': True,  # 是否添加60分钟移动平均特征
    }
    
    # 模型配置（针对高频数据调整）
    MODEL_CONFIG = {
        # 基线模型配置
        'baseline_model': 'extra_trees',
        'baseline_params': {
            'n_estimators': 50,     # 减少树的数量避免过拟合
            'max_depth': 10,        # 限制树的深度
            'min_samples_split': 10, # 增加分裂所需最小样本数
            'min_samples_leaf': 5,   # 增加叶节点最小样本数
            'max_features': 'sqrt',  # 减少特征选择数量
            'random_state': 42,
            'n_jobs': -1
        },
        
        # 监督学习配置（根据12Hz采样频率调整）
        'lookback': 720,   # 历史窗口长度（约1分钟，考虑降采样后）
        'horizon': 180,    # 预测步长（约15分钟，考虑降采样后）
        'stride': 6,       # 样本构造步长（约30秒间隔）
        'test_ratio': 0.2, # 测试集比例
        
        # 监督模型配置
        'supervisor_model': 'extra_trees',
        'supervisor_params': {
            'n_estimators': 200,
            'random_state': 42,
            'n_jobs': -1
        }
    }
    
    # 特征列定义
    FEATURE_COLUMNS = {
        # 目标变量优先级（用于CF构造）
        'y_candidates_econ': [
            'TE_8319A.AV_0#',  # 省煤器上部出口烟气温度（左）
            'TE_8319B.AV_0#',  # 省煤器上部出口烟气温度（右）
            'TE_8332A.AV_0#',  # 锅炉出口蒸汽温度
            'TE_8303.AV_0#',   # 一次风空气预热器出口空气温度
            'TE_8304.AV_0#'    # 二次风空气预热器出口空气温度
        ],
        
        'y_candidates_sh': [
            'TE_8332A.AV_0#',  # 锅炉出口蒸汽温度
            'TE_8319A.AV_0#',  # 省煤器上部出口烟气温度（左）
            'TE_8319B.AV_0#',  # 省煤器上部出口烟气温度（右）
        ],
        
        # 特征变量
        'flow_features': [
            'FT_8301.AV_0#',   # 一次风机出口流量
            'FT_8302.AV_0#',   # 二次风机出口流量
            'FT_8306A.AV_0#',  # 回风室风量（左）
            'FT_8306B.AV_0#',  # 回风室风量（右）
            'ZZQBCHLL.AV_0#',  # 主蒸汽流量（补偿后）
            'YJJWSLL.AV_0#',   # 一次减温水流量输出
        ],
        
        'temp_features': [
            'TE_8313B.AV_0#',  # 炉膛上部温度（右）
            'TE_8303.AV_0#',   # 一次风空气预热器出口空气温度
            'TE_8304.AV_0#',   # 二次风空气预热器出口空气温度
        ],
        
        'pressure_features': [
            'PT_8313A.AV_0#', 'PT_8313B.AV_0#', 'PT_8313C.AV_0#',
            'PT_8313D.AV_0#', 'PT_8313E.AV_0#', 'PT_8313F.AV_0#',
            'PTCA_8322A.AV_0#', 'PTCA_8324.AV_0#',
            'SXLTCYZ.AV_0#', 'SXLTCYY.AV_0#',
            'ZCLCCY.AV_0#', 'YCLCCY.AV_0#'
        ],
        
        'air_features': [
            'AIR_8301A.AV_0#', # 省煤器上部入口烟气含氧量（左）
            'AIR_8301B.AV_0#', # 省煤器上部入口烟气含氧量（右）
        ],
        
        'valve_features': [
            'TV_8329ZC.AV_0#', # 一次减温器出口蒸汽温度调节阀
        ],
        
        'other_features': [
            'YFJ3_AI.AV_0#',   # 引风机电机电流
            'YFJ3_ZD1.AV_0#',  # 引风机轴承座振动（A）
            'YFJ3_ZD2.AV_0#',  # 引风机轴承座振动（B）
        ]
    }
    
    # 吹灰检测配置
    BLOWING_CONFIG = {
        'delta_threshold': 0.1,    # CF相对下降阈值
        'z_threshold': 2.0,        # 标准化异常阈值
        'hold_min': 5,             # 最小持续时长
        'gap_min': 30,             # 最小间隔时长
    }
    
    # 可视化配置
    VIZ_CONFIG = {
        'figsize': (12, 8),
        'dpi': 300,
        'style': 'seaborn-v0_8',
        'colors': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'],
    }
    
    # 文件路径配置
    PATHS = {
        'results_dir': 'results',
        'models_dir': 'models',
        'bundle_dir': 'bundle',
        'diag_dir': 'diagnosis',
    }

    @classmethod
    def get_all_feature_columns(cls):
        """获取所有特征列"""
        all_features = []
        feature_groups = [
            cls.FEATURE_COLUMNS['flow_features'],
            cls.FEATURE_COLUMNS['temp_features'],
            cls.FEATURE_COLUMNS['pressure_features'],
            cls.FEATURE_COLUMNS['air_features'],
            cls.FEATURE_COLUMNS['valve_features'],
            cls.FEATURE_COLUMNS['other_features']
        ]
        for group in feature_groups:
            all_features.extend(group)
        return all_features
    
    @classmethod
    def get_available_features(cls, columns):
        """根据数据列获取可用特征"""
        all_features = cls.get_all_feature_columns()
        return [col for col in all_features if col in columns]
