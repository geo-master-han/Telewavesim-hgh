import numpy as np
from obspy import Stream,read

def calculate_snr(stream, window_length=10.0):
    """
    计算三分量波形的信噪比（SNR）
    
    参数：
        stream: Stream对象（包含Z、1、2三分量数据，必须包含sac.o头段信息）
        window_length: 噪声/信号窗口长度（秒）
        
    返回：
        (Z_snr, N_snr, E_snr): 三个分量的SNR值（垂向、北向、东向）
        如果某分量计算失败，对应位置返回None
    """
    # 初始化结果
    snr_results = []
    
    # 检查输入有效性
    if not isinstance(stream, Stream) or len(stream) < 3:
        raise ValueError("输入需要包含至少3个分量的Stream对象")
    
    if not hasattr(stream[0].stats, 'sac') or not hasattr(stream[0].stats.sac, 'o'):
        raise ValueError("Stream中缺少sac.o头段信息（P波到时）")
    
    # 获取P波到时（相对于数据开始时间）
    p_arrival = stream[0].stats.sac.o
    
    # 确保窗口长度合理
    if window_length <= 0:
        raise ValueError("窗口长度必须为正数")
    
    # 按照Z、N、E分量顺序处理
    for tr in stream:
        try:
            # 复制trace避免修改原数据
            trace = tr.copy()
            
            # 计算绝对时间范围
            starttime = trace.stats.starttime
            noise_start = starttime + (p_arrival - window_length)
            noise_end = starttime + p_arrival
            signal_start = starttime + p_arrival
            signal_end = starttime + (p_arrival + window_length)
            
            # 截取数据
            noise_data = trace.slice(noise_start, noise_end).data
            signal_data = trace.slice(signal_start, signal_end).data
            
            # 计算RMS（添加小量避免除零）
            noise_rms = np.sqrt(np.mean(noise_data**2)) + 1e-10
            signal_rms = np.sqrt(np.mean(signal_data**2)) + 1e-10
            
            # 计算SNR（保留2位小数）
            snr = round(signal_rms / noise_rms, 2)
            snr_results.append(snr)
            
        except Exception as e:
            print(f"计算分量 {trace.id} SNR失败: {str(e)}")
            snr_results.append(None)
    
    # 返回结果顺序对应Z、N、E分量
    return tuple(snr_results[:3])  # 确保只返回前三个分量结果



import os
import glob


def load_streams_from_sac(base_path, stationname):
    """
    从保存的SAC文件中重建Stream列表
    
    Args:
        base_path: 基础路径 (如: '/mnt/d/{Region}/{network}/RF/{stationname}/Ori/')
        stationname: 台站名称
        
    Returns:
        list[Stream]: 每个元素是一个地震事件的三分量Stream
    """
    # 定义分量目录
    subdirs = {
        '1': os.path.join(base_path, 'BH1'),
        '2': os.path.join(base_path, 'BH2'), 
        'Z': os.path.join(base_path, 'BHZ')
    }
    
    # 获取所有事件的时间戳（通过Z分量文件识别）
    z_files = sorted(glob.glob(os.path.join(subdirs['Z'], '*.sac')))
    event_streams = []
    
    for z_file in z_files:
        # 从文件名提取时间戳（假设格式为 NET.STA.LOC.CHANNEL_YYYY-MM-DDTHHMMSS.sac）
        basename = os.path.basename(z_file)
        time_str = basename.split('_')[-1].split('.')[0]  # 提取 "YYYY-MM-DDTHHMMSS"
        
        # 构建三个分量的文件名
        components = {
            'Z': z_file,
            '1': z_file.replace('BHZ', 'BH1'),
            '2': z_file.replace('BHZ', 'BH2')
        }
        
        # 检查所有分量是否存在
        if not all(os.path.exists(f) for f in components.values()):
            print(f"警告：事件 {time_str} 缺少分量，跳过")
            continue
            
        # 读取三个分量并合并为Stream
        stream = Stream()
        for comp, filepath in components.items():
            try:
                stream += read(filepath)
            except Exception as e:
                print(f"读取 {filepath} 失败: {str(e)}")
                break
        else:  # 仅当所有分量成功读取时添加
            if len(stream) == 3:  # 确保是三分量
                event_streams.append(stream)
    
    return event_streams


def ensure_directory_exists(directory_path):
    """
    检查指定的目录是否存在。如果不存在，则创建该目录。
    :param directory_path: 目标目录的路径
    """
    if os.path.exists(directory_path):
        if os.path.isdir(directory_path):
            print(f"目录 '{directory_path}' 已存在，继续执行。")
        else:
            raise NotADirectoryError(f"路径 '{directory_path}' 存在但不是一个目录。")
    else:
        os.makedirs(directory_path)
        print(f"目录 '{directory_path}' 不存在，已创建。")

import numpy as np
from scipy.fft import fft, fftfreq
from obspy import Stream

def remove_sine_noise(st_rf0, threshold_ratio=0.1):
    """
    从Stream中移除包含单频噪声的Trace
    Args:
        st_rf0: obspy.Stream对象，包含接收函数数据
        threshold_ratio: 峰值能量与总能量的比值阈值（默认0.1）
    Returns:
        clean_stream: 清理后的Stream对象
        noise_log: 检测到的噪声信息列表，每个元素为字典格式：
                  {'index': 原索引, 'freq': 主频(Hz), 'baz': 背方位角}
    """
    def detect_sine_noise(trace, ratio):
        """嵌套的噪声检测函数"""
        data = trace.data
        npts = len(data)
        sr = trace.stats.sampling_rate
        yf = np.abs(fft(data))[:npts//2]
        xf = fftfreq(npts, 1/sr)[:npts//2]
        dom_freq = xf[np.argmax(yf)]
        return (np.max(yf)/np.sum(yf)) > ratio, dom_freq

    clean_stream = st_rf0.copy()
    noise_log = []
    
    for i in range(len(clean_stream) - 1, -1, -1):  # 倒序遍历
        tr = clean_stream[i]
        is_noise, freq = detect_sine_noise(tr, threshold_ratio)
        if is_noise:
            noise_log.append({
                'index': i,
                'freq': float(freq),
                'baz': float(tr.stats.get('baz', np.nan))
            })
            del clean_stream[i]
    
    # 打印检测结果
    if noise_log:
        print(f"检测到 {len(noise_log)} 个含噪声的Trace:")
        for log in noise_log:
            print(f"索引 {log['index']}: 主频 {log['freq']:.2f} Hz, 背方位角 {log['baz']:.1f}°")
    else:
        print("未检测到单频噪声")
    
    return clean_stream, noise_log















