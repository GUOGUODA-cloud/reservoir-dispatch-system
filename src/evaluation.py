import pandas as pd

from src.hydro_model import simulate_reservoir_operation


def evaluate_operation_result(result_df, reservoir_params):
    """
    对单套调度预案的演算结果进行风险评价。

    评价逻辑分为两层：
    1. 是否真正超限：超过防洪高水位、超过下游安全泄量；
    2. 即使没有超限，也评价水位和泄量接近控制阈值的程度。

    这样可以避免多个低风险方案风险分全部为 0，导致推荐结果区分度不足。
    """

    flood_limit_level = reservoir_params["flood_limit_level"]
    flood_high_level = reservoir_params["flood_high_level"]
    downstream_safe_release = reservoir_params["downstream_safe_release"]

    max_level = result_df["water_level_m"].max()
    max_release = result_df["release_m3s"].max()
    max_inflow = result_df["inflow_m3s"].max()

    # 超过防洪高水位的小时数
    exceed_flood_high_hours = int(
        (result_df["water_level_m"] > flood_high_level).sum()
    )

    # 超过下游安全泄量的小时数
    exceed_downstream_safe_hours = int(
        (result_df["release_m3s"] > downstream_safe_release).sum()
    )

    # 洪峰削减率，越高说明削峰效果越好
    if max_inflow > 0:
        peak_reduction_rate = (max_inflow - max_release) / max_inflow * 100
    else:
        peak_reduction_rate = 0

    # 真正超限幅度
    level_excess = max(0, max_level - flood_high_level)
    release_excess = max(0, max_release - downstream_safe_release)

    # 水库压力指数：
    # 水位低于汛限水位时压力为 0；
    # 水位从汛限水位接近防洪高水位时，压力逐渐增大；
    # 超过防洪高水位后，压力继续叠加到超限惩罚中。
    available_buffer = max(flood_high_level - flood_limit_level, 0.1)
    reservoir_pressure = max(0, (max_level - flood_limit_level) / available_buffer) * 20

    # 下游压力指数：
    # 下泄流量越接近下游安全泄量，压力越大；
    # 超过安全泄量后，额外通过 release_excess 加重惩罚。
    downstream_pressure = (max_release / max(downstream_safe_release, 1)) * 10

    # 综合风险分：越低越好
    risk_score = (
        reservoir_pressure
        + downstream_pressure
        + level_excess * 30
        + exceed_flood_high_hours * 5
        + release_excess / max(downstream_safe_release, 1) * 20
        + exceed_downstream_safe_hours * 3
    )

    # 风险等级
    if risk_score < 40:
        risk_level = "低风险"
    elif risk_score < 100:
        risk_level = "中风险"
    else:
        risk_level = "高风险"

    metrics = {
        "max_level": max_level,
        "max_release": max_release,
        "max_inflow": max_inflow,
        "exceed_flood_high_hours": exceed_flood_high_hours,
        "exceed_downstream_safe_hours": exceed_downstream_safe_hours,
        "peak_reduction_rate": peak_reduction_rate,
        "reservoir_pressure": reservoir_pressure,
        "downstream_pressure": downstream_pressure,
        "risk_score": risk_score,
        "risk_level": risk_level
    }

    return metrics


def batch_evaluate_plans(inflow_df, plans_df, reservoir_params):
    """
    对多套调度预案进行批量演算和风险评价。

    inflow_df: 暴雨入库流量过程
    plans_df: 候选预案表
    reservoir_params: 水库工程参数

    返回：
    summary_df: 每套预案的风险指标汇总表
    all_results: 每套预案的逐时计算结果，字典形式
    """

    summary_records = []
    all_results = {}

    for _, plan_row in plans_df.iterrows():
        plan_params = plan_row.to_dict()

        result_df = simulate_reservoir_operation(
            inflow_df=inflow_df,
            reservoir_params=reservoir_params,
            plan_params=plan_params
        )

        metrics = evaluate_operation_result(
            result_df=result_df,
            reservoir_params=reservoir_params
        )

        record = {
            "plan_id": plan_params["plan_id"],
            "plan_name": plan_params["plan_name"],
            "pre_release_start_hour": plan_params["pre_release_start_hour"],
            "target_control_level": plan_params["target_control_level"],
            "trigger_level": plan_params["trigger_level"],
            "max_allowed_release": plan_params["max_allowed_release"],
            "base_release": plan_params["base_release"],

            "max_level": metrics["max_level"],
            "max_release": metrics["max_release"],
            "max_inflow": metrics["max_inflow"],
            "exceed_flood_high_hours": metrics["exceed_flood_high_hours"],
            "exceed_downstream_safe_hours": metrics["exceed_downstream_safe_hours"],
            "peak_reduction_rate": metrics["peak_reduction_rate"],
            "risk_score": metrics["risk_score"],
            "risk_level": metrics["risk_level"]
        }

        summary_records.append(record)
        all_results[plan_params["plan_id"]] = result_df

    summary_df = pd.DataFrame(summary_records)

    # 按综合风险分和关键工程指标综合排序
    # 先保证风险分低，再比较超限时长、最高水位和最大下泄流量
    summary_df = summary_df.sort_values(
        by=[
            "risk_score",
            "exceed_flood_high_hours",
            "exceed_downstream_safe_hours",
            "max_level",
            "max_release",
            "peak_reduction_rate"
        ],
        ascending=[True, True, True, True, True, False]
    ).reset_index(drop=True)

    summary_df.insert(0, "rank", range(1, len(summary_df) + 1))

    return summary_df, all_results