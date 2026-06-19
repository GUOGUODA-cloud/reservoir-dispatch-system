import pandas as pd


def level_to_storage(level, dead_level, dead_storage, storage_per_meter):
    """
    水位转换为库容。

    level: 当前水位，单位 m
    dead_level: 死水位，单位 m
    dead_storage: 死库容，单位 m3
    storage_per_meter: 水位每升高 1 m 增加的库容，单位 m3/m
    """
    return dead_storage + (level - dead_level) * storage_per_meter


def storage_to_level(storage, dead_level, dead_storage, storage_per_meter):
    """
    库容转换为水位。
    """
    return dead_level + (storage - dead_storage) / storage_per_meter


def calculate_release(current_level, inflow, time_hour, reservoir_params, plan_params):
    """
    根据当前水位、入库流量和调度预案计算下泄流量。

    current_level: 当前水位，单位 m
    inflow: 当前入库流量，单位 m3/s
    time_hour: 当前时刻，单位 h
    reservoir_params: 水库工程参数
    plan_params: 调度预案参数
    """

    trigger_level = plan_params["trigger_level"]
    base_release = plan_params["base_release"]
    max_allowed_release = plan_params["max_allowed_release"]

    # 这两个参数是多预案生成模块新增的
    pre_release_start_hour = plan_params.get("pre_release_start_hour", 0)
    target_control_level = plan_params.get(
        "target_control_level",
        reservoir_params["flood_limit_level"]
    )

    max_release_capacity = reservoir_params["max_release_capacity"]
    downstream_safe_release = reservoir_params["downstream_safe_release"]
    flood_high_level = reservoir_params["flood_high_level"]

    # 情况1：水位超过防洪高水位，优先保护水库安全
    if current_level >= flood_high_level:
        release = min(
            max_release_capacity,
            max(inflow, downstream_safe_release)
        )

    # 情况2：已经进入预泄时段，且水位高于目标控制水位
    elif time_hour >= pre_release_start_hour and current_level > target_control_level:
        release = min(
            max_allowed_release,
            max_release_capacity
        )

    # 情况3：水位达到触发泄洪水位，开始按预案泄洪
    elif current_level >= trigger_level:
        release = min(
            inflow,
            max_allowed_release,
            max_release_capacity
        )

    # 情况4：水位较低，只维持基础下泄
    else:
        release = base_release

    # 下泄流量不能为负
    release = max(release, 0)

    return release


def simulate_reservoir_operation(inflow_df, reservoir_params, plan_params, dt_seconds=3600):
    """
    对单套调度预案进行逐时水库调度演算。

    inflow_df: 入库流量过程表，必须包含 time_hour 和 inflow_m3s
    reservoir_params: 水库工程参数
    plan_params: 调度预案参数
    dt_seconds: 时间步长，默认 1 小时 = 3600 秒

    返回：
    DataFrame，包含每小时入库流量、下泄流量、水位、库容等结果。
    """

    dead_level = reservoir_params["dead_level"]
    dead_storage = reservoir_params["dead_storage"]
    storage_per_meter = reservoir_params["storage_per_meter"]
    initial_level = reservoir_params["initial_level"]

    current_storage = level_to_storage(
        level=initial_level,
        dead_level=dead_level,
        dead_storage=dead_storage,
        storage_per_meter=storage_per_meter
    )

    results = []

    for _, row in inflow_df.iterrows():
        time_hour = row["time_hour"]
        inflow = row["inflow_m3s"]

        current_level = storage_to_level(
            storage=current_storage,
            dead_level=dead_level,
            dead_storage=dead_storage,
            storage_per_meter=storage_per_meter
        )

        release = calculate_release(
            current_level=current_level,
            inflow=inflow,
            time_hour=time_hour,
            reservoir_params=reservoir_params,
            plan_params=plan_params
        )

        results.append({
            "time_hour": time_hour,
            "inflow_m3s": inflow,
            "release_m3s": release,
            "water_level_m": current_level,
            "storage_m3": current_storage
        })

        # 水量平衡：V(t+1)=V(t)+(Qin-Qout)Δt
        next_storage = current_storage + (inflow - release) * dt_seconds

        # 库容不能低于死库容
        current_storage = max(next_storage, dead_storage)

    result_df = pd.DataFrame(results)

    return result_df