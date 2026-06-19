import pandas as pd
from itertools import product


def generate_dispatch_plans(reservoir_params):
    """
    自动生成多套水库防洪调度预案。

    每套预案由以下参数组成：
    1. 预泄开始时间
    2. 目标控制水位
    3. 触发泄洪水位
    4. 最大允许下泄流量
    5. 基础下泄流量

    参数：
    reservoir_params: 水库工程参数字典

    返回：
    plans_df: 候选调度预案表
    """

    flood_limit_level = reservoir_params["flood_limit_level"]
    downstream_safe_release = reservoir_params["downstream_safe_release"]

    # 预泄开始时间，单位：小时
    pre_release_start_hours = [0, 6, 12, 18]

    # 目标控制水位：相对汛限水位降低多少
    target_level_offsets = [0.0, -1.0]

    # 触发泄洪水位：相对汛限水位降低多少
    trigger_level_offsets = [0.0, -0.5]

    # 最大允许下泄流量：按下游安全泄量的倍数取值
    max_release_factors = [0.8, 1.0, 1.1]

    # 基础下泄流量：按下游安全泄量的倍数取值
    base_release_factors = [0.1, 0.2]

    plans = []
    plan_id = 1

    for pre_start, target_offset, trigger_offset, release_factor, base_factor in product(
        pre_release_start_hours,
        target_level_offsets,
        trigger_level_offsets,
        max_release_factors,
        base_release_factors
    ):
        target_control_level = flood_limit_level + target_offset
        trigger_level = flood_limit_level + trigger_offset
        max_allowed_release = downstream_safe_release * release_factor
        base_release = downstream_safe_release * base_factor

        plans.append({
            "plan_id": plan_id,
            "plan_name": f"预案{plan_id}",
            "pre_release_start_hour": pre_start,
            "target_control_level": target_control_level,
            "trigger_level": trigger_level,
            "max_allowed_release": max_allowed_release,
            "base_release": base_release,
            "release_factor": release_factor,
            "base_release_factor": base_factor
        })

        plan_id += 1

    plans_df = pd.DataFrame(plans)

    return plans_df