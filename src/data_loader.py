import pandas as pd


def load_folsom_real_data(file_path):
    """
    读取 Folsom Lake 真实水库数据。

    文件需要包含：
    date, time_hour, inflow_m3s, release_m3s, elevation_m
    """

    df = pd.read_csv(file_path)

    required_columns = [
        "date",
        "time_hour",
        "inflow_m3s",
        "release_m3s",
        "elevation_m"
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"真实数据缺少必要字段：{missing_columns}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


def extract_real_inflow_window(real_df, start_date, end_date):
    """
    从真实水库数据中截取指定时间窗口，
    并转换成调度模型需要的入库流量格式。

    返回：
    inflow_df: 只包含 time_hour 和 inflow_m3s，用于水库调度计算
    window_df: 包含入库、出库、水位等完整真实数据，用于展示
    """

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    window_df = real_df[
        (real_df["date"] >= start_date) &
        (real_df["date"] <= end_date)
    ].copy()

    if window_df.empty:
        raise ValueError("所选真实数据时间窗口为空，请检查起止日期。")

    window_df = window_df.reset_index(drop=True)

    # 真实数据是日尺度，因此相邻两天间隔按 24 小时处理
    window_df["time_hour"] = window_df.index * 24

    inflow_df = window_df[["time_hour", "inflow_m3s"]].copy()

    return inflow_df, window_df