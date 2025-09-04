"""
吹灰检测模块
实现吹灰事件自动识别功能
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from config import Config
from utils import log_info, log_error

class BlowingDetector:
    """吹灰事件检测器"""
    
    def __init__(self, config: Dict = None):
        """初始化吹灰检测器"""
        self.config = config if config else Config.BLOWING_CONFIG
        
        # 检测参数
        self.delta_threshold = self.config.get('delta_threshold', 0.1)  # CF相对下降阈值
        self.z_threshold = self.config.get('z_threshold', 2.0)          # 标准化异常阈值
        self.hold_min = self.config.get('hold_min', 5)                  # 最小持续时长
        self.gap_min = self.config.get('gap_min', 30)                   # 最小间隔时长
        
        # 检测结果
        self.blowing_events = []
        self.detection_signals = None
    
    def detect_cf_drops(self, cf_series: pd.Series, 
                       window: int = 30) -> pd.Series:
        """检测CF快速下降"""
        log_info(f"Detecting CF drops for {cf_series.name}")
        
        # 计算滑动窗口的变化率
        cf_diff = cf_series.diff()
        cf_pct_change = cf_series.pct_change()
        
        # 计算滑动窗口统计
        rolling_mean = cf_series.rolling(window=window, min_periods=1).mean()
        rolling_std = cf_series.rolling(window=window, min_periods=1).std()
        
        # 检测标准：
        # 1. 绝对下降幅度
        drop_signal1 = cf_diff < -self.delta_threshold
        
        # 2. 相对下降幅度
        drop_signal2 = cf_pct_change < -self.delta_threshold
        
        # 3. 标准化异常（低于均值2个标准差）
        z_scores = (cf_series - rolling_mean) / (rolling_std + 1e-8)
        drop_signal3 = z_scores < -self.z_threshold
        
        # 综合信号（任一条件满足）
        drop_signal = drop_signal1 | drop_signal2 | drop_signal3
        
        return drop_signal
    
    def detect_temperature_changes(self, df: pd.DataFrame, 
                                 temp_cols: List[str] = None) -> pd.Series:
        """检测温度变化（辅助信号）"""
        if temp_cols is None:
            temp_cols = [
                'TE_8332A.AV_0#',  # 锅炉出口蒸汽温度
                'TE_8319A.AV_0#',  # 省煤器上部出口烟气温度（左）
                'TE_8319B.AV_0#',  # 省煤器上部出口烟气温度（右）
            ]
        
        available_temp_cols = [col for col in temp_cols if col in df.columns]
        
        if not available_temp_cols:
            log_info("No temperature columns available for blowing detection")
            return pd.Series(False, index=df.index)
        
        log_info(f"Detecting temperature changes using columns: {available_temp_cols}")
        
        temp_signals = []
        for col in available_temp_cols:
            temp_series = df[col]
            
            # 计算温度变化率
            temp_diff = temp_series.diff()
            temp_pct_change = temp_series.pct_change()
            
            # 检测显著下降
            temp_drop = (temp_diff < -5) | (temp_pct_change < -0.02)  # 下降5度或2%
            temp_signals.append(temp_drop)
        
        # 合并所有温度信号
        combined_temp_signal = pd.Series(False, index=df.index)
        for signal in temp_signals:
            combined_temp_signal |= signal
        
        return combined_temp_signal
    
    def detect_flow_changes(self, df: pd.DataFrame, 
                          flow_cols: List[str] = None) -> pd.Series:
        """检测流量变化（辅助信号）"""
        if flow_cols is None:
            flow_cols = [
                'YJJWSLL.AV_0#',   # 一次减温水流量输出
                'ZZQBCHLL.AV_0#',  # 主蒸汽流量（补偿后）
            ]
        
        available_flow_cols = [col for col in flow_cols if col in df.columns]
        
        if not available_flow_cols:
            log_info("No flow columns available for blowing detection")
            return pd.Series(False, index=df.index)
        
        log_info(f"Detecting flow changes using columns: {available_flow_cols}")
        
        flow_signals = []
        for col in available_flow_cols:
            flow_series = df[col]
            
            # 计算流量变化率
            flow_diff = flow_series.diff()
            flow_pct_change = flow_series.pct_change()
            
            # 检测显著增加（吹灰可能导致流量增加）
            flow_increase = (flow_diff > 2) | (flow_pct_change > 0.05)  # 增加2单位或5%
            flow_signals.append(flow_increase)
        
        # 合并所有流量信号
        combined_flow_signal = pd.Series(False, index=df.index)
        for signal in flow_signals:
            combined_flow_signal |= signal
        
        return combined_flow_signal
    
    def merge_detection_signals(self, cf_signals: Dict[str, pd.Series],
                              temp_signal: pd.Series = None,
                              flow_signal: pd.Series = None) -> pd.Series:
        """合并各种检测信号"""
        log_info("Merging detection signals...")
        
        # 合并CF信号
        combined_cf_signal = pd.Series(False, index=list(cf_signals.values())[0].index)
        for cf_type, signal in cf_signals.items():
            combined_cf_signal |= signal
        
        # 合并所有信号
        final_signal = combined_cf_signal.copy()
        
        if temp_signal is not None:
            # 温度信号作为增强（同时发生时权重更高）
            final_signal |= temp_signal
        
        if flow_signal is not None:
            # 流量信号作为增强
            final_signal |= flow_signal
        
        return final_signal
    
    def filter_events_by_duration(self, signal: pd.Series) -> pd.Series:
        """根据持续时间过滤事件"""
        log_info(f"Filtering events by minimum duration: {self.hold_min}")
        
        filtered_signal = signal.copy()
        
        # 查找连续的True区间
        signal_diff = signal.astype(int).diff()
        starts = signal_diff[signal_diff == 1].index
        ends = signal_diff[signal_diff == -1].index
        
        # 处理边界情况
        if signal.iloc[0]:
            starts = [signal.index[0]] + starts.tolist()
        if signal.iloc[-1]:
            ends = ends.tolist() + [signal.index[-1]]
        
        # 过滤持续时间不足的事件
        for start, end in zip(starts, ends):
            duration = (end - start) if isinstance(start, (int, np.integer)) else len(signal.loc[start:end])
            if duration < self.hold_min:
                filtered_signal.loc[start:end] = False
        
        return filtered_signal
    
    def filter_events_by_gap(self, signal: pd.Series) -> pd.Series:
        """根据最小间隔过滤事件"""
        log_info(f"Filtering events by minimum gap: {self.gap_min}")
        
        filtered_signal = signal.copy()
        
        # 查找事件起始点
        signal_diff = signal.astype(int).diff()
        event_starts = signal_diff[signal_diff == 1].index.tolist()
        
        if len(event_starts) <= 1:
            return filtered_signal
        
        # 检查事件间隔
        events_to_remove = []
        for i in range(1, len(event_starts)):
            prev_start = event_starts[i-1]
            curr_start = event_starts[i]
            
            gap = (curr_start - prev_start) if isinstance(prev_start, (int, np.integer)) else len(signal.loc[prev_start:curr_start])
            
            if gap < self.gap_min:
                # 移除较弱的事件（信号强度较低的）
                prev_strength = signal.loc[prev_start:].idxmax()
                curr_strength = signal.loc[curr_start:].idxmax()
                
                if signal.loc[prev_strength] > signal.loc[curr_strength]:
                    events_to_remove.append(i)
                else:
                    events_to_remove.append(i-1)
        
        # 移除标记的事件
        for idx in events_to_remove:
            if idx < len(event_starts):
                start = event_starts[idx]
                # 找到事件结束点
                end_candidates = signal_diff[signal_diff == -1].index
                end = end_candidates[end_candidates > start].min() if len(end_candidates[end_candidates > start]) > 0 else signal.index[-1]
                filtered_signal.loc[start:end] = False
        
        return filtered_signal
    
    def detect_blowing_events(self, df: pd.DataFrame, 
                            cf_df: pd.DataFrame) -> Dict[str, Any]:
        """检测吹灰事件"""
        log_info("Starting blowing event detection...")
        
        # 1. 检测CF下降信号
        cf_signals = {}
        for cf_col in ['CF_econ', 'CF_sh']:
            if cf_col in cf_df.columns:
                cf_signals[cf_col] = self.detect_cf_drops(cf_df[cf_col])
        
        if not cf_signals:
            log_error("No CF columns available for blowing detection")
            return {'events': [], 'signals': None}
        
        # 2. 检测温度变化信号
        temp_signal = self.detect_temperature_changes(df)
        
        # 3. 检测流量变化信号
        flow_signal = self.detect_flow_changes(df)
        
        # 4. 合并信号
        combined_signal = self.merge_detection_signals(cf_signals, temp_signal, flow_signal)
        
        # 5. 根据持续时间过滤
        duration_filtered = self.filter_events_by_duration(combined_signal)
        
        # 6. 根据间隔过滤
        final_signal = self.filter_events_by_gap(duration_filtered)
        
        # 7. 提取事件列表
        events = self.extract_event_list(final_signal, cf_df)
        
        # 保存检测信号和结果
        self.detection_signals = {
            'cf_signals': cf_signals,
            'temp_signal': temp_signal,
            'flow_signal': flow_signal,
            'combined_signal': combined_signal,
            'final_signal': final_signal
        }
        self.blowing_events = events
        
        log_info(f"Blowing detection completed. Found {len(events)} events.")
        
        return {
            'events': events,
            'signals': self.detection_signals,
            'n_events': len(events)
        }
    
    def extract_event_list(self, signal: pd.Series, 
                         cf_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """从信号中提取事件列表"""
        events = []
        
        # 查找连续的True区间
        signal_diff = signal.astype(int).diff()
        starts = signal_diff[signal_diff == 1].index.tolist()
        ends = signal_diff[signal_diff == -1].index.tolist()
        
        # 处理边界情况
        if signal.iloc[0]:
            starts = [signal.index[0]] + starts
        if signal.iloc[-1]:
            ends = ends + [signal.index[-1]]
        
        # 创建事件列表
        for i, (start, end) in enumerate(zip(starts, ends)):
            # 计算事件特征
            duration = (end - start) if isinstance(start, (int, np.integer)) else len(signal.loc[start:end])
            
            # 计算CF变化
            cf_changes = {}
            for cf_col in ['CF_econ', 'CF_sh']:
                if cf_col in cf_df.columns:
                    cf_before = cf_df[cf_col].loc[:start].iloc[-10:].mean() if len(cf_df.loc[:start]) >= 10 else np.nan
                    cf_after = cf_df[cf_col].loc[end:].iloc[:10].mean() if len(cf_df.loc[end:]) >= 10 else np.nan
                    cf_change = (cf_after - cf_before) if not (np.isnan(cf_before) or np.isnan(cf_after)) else np.nan
                    cf_changes[cf_col] = {
                        'before': cf_before,
                        'after': cf_after,
                        'change': cf_change,
                        'relative_change': cf_change / cf_before if cf_before != 0 else np.nan
                    }
            
            event = {
                'event_id': i + 1,
                'start_index': start,
                'end_index': end,
                'duration': duration,
                'cf_changes': cf_changes,
                'signal_strength': signal.loc[start:end].sum()
            }
            
            events.append(event)
        
        return events
    
    def get_blowing_summary(self) -> Dict[str, Any]:
        """获取吹灰检测摘要"""
        if not self.blowing_events:
            return {'status': 'no_events_detected'}
        
        # 计算统计信息
        durations = [event['duration'] for event in self.blowing_events]
        cf_econ_changes = [event['cf_changes'].get('CF_econ', {}).get('change', np.nan) 
                          for event in self.blowing_events]
        cf_sh_changes = [event['cf_changes'].get('CF_sh', {}).get('change', np.nan) 
                        for event in self.blowing_events]
        
        summary = {
            'status': 'events_detected',
            'n_events': len(self.blowing_events),
            'avg_duration': np.mean(durations),
            'total_duration': sum(durations),
            'avg_cf_econ_change': np.nanmean(cf_econ_changes),
            'avg_cf_sh_change': np.nanmean(cf_sh_changes),
            'detection_params': {
                'delta_threshold': self.delta_threshold,
                'z_threshold': self.z_threshold,
                'hold_min': self.hold_min,
                'gap_min': self.gap_min
            },
            'events': self.blowing_events
        }
        
        return summary
    
    def save_blowing_results(self, save_path: str) -> None:
        """保存吹灰检测结果"""
        from utils import save_json
        
        results = {
            'summary': self.get_blowing_summary(),
            'detection_params': {
                'delta_threshold': self.delta_threshold,
                'z_threshold': self.z_threshold,
                'hold_min': self.hold_min,
                'gap_min': self.gap_min
            }
        }
        
        save_json(results, save_path)
        log_info(f"Blowing detection results saved to: {save_path}")
    
    def create_blowing_indicators(self, df_length: int) -> pd.DataFrame:
        """创建吹灰指示器DataFrame"""
        indicators = pd.DataFrame(index=range(df_length))
        indicators['is_blowing'] = False
        indicators['event_id'] = 0
        
        for event in self.blowing_events:
            start = event['start_index']
            end = event['end_index']
            event_id = event['event_id']
            
            indicators.loc[start:end, 'is_blowing'] = True
            indicators.loc[start:end, 'event_id'] = event_id
        
        return indicators
