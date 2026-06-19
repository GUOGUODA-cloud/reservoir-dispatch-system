import numpy as np
import pandas as pd


def generate_inflow_scenario(
    scenario_type="短历时强暴雨",
    duration_hours=72,
    peak_flow=1200,
    peak_time=30,
    base_flow=80
):
    """
    生成水库入库流量过程。

    参数说明：
    scenario_type: 暴雨类型
    duration_hours: 模拟总时长，单位：小时
    peak_flow: 洪峰流量，单位：m3/s
    peak_time: 洪峰出现时间，单位：小时
    base_flow: 基础入库流量，单位：m3/s

    返回：
    DataFrame，包含 time_hour 和 inflow_m3s 两列。
    """

    time_hours = np.arange(0, duration_hours + 1)

    if scenario_type == "常规降雨":
        sigma = 12
        inflow = base_flow + (peak_flow - base_flow) * np.exp(
            -0.5 * ((time_hours - peak_time) / sigma) ** 2
        )

    elif scenario_type == "短历时强暴雨":
        sigma = 6
        inflow = base_flow + (peak_flow - base_flow) * np.exp(
            -0.5 * ((time_hours - peak_time) / sigma) ** 2
        )

    elif scenario_type == "连续降雨":
        sigma1 = 10
        sigma2 = 14
        inflow1 = 0.65 * (peak_flow - base_flow) * np.exp(
            -0.5 * ((time_hours - (peak_time - 10)) / sigma1) ** 2
        )
        inflow2 = 0.85 * (peak_flow - base_flow) * np.exp(
            -0.5 * ((time_hours - (peak_time + 12)) / sigma2) ** 2
        )
        inflow = base_flow + inflow1 + inflow2

    elif scenario_type == "极端暴雨":
        sigma = 8
        inflow = base_flow + 1.25 * (peak_flow - base_flow) * np.exp(
            -0.5 * ((time_hours - peak_time) / sigma) ** 2
        )

    else:
        raise ValueError("未知暴雨类型，请检查 scenario_type。")

    result = pd.DataFrame({
        "time_hour": time_hours,
        "inflow_m3s": inflow
    })

    return result