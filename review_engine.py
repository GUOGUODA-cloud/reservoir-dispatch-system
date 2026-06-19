from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import pandas as pd


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return default
        return int(value)
    except Exception:
        return default


def _round_value(value: Any, digits: int = 3):
    try:
        if pd.isna(value):
            return None
        if isinstance(value, (int, float)):
            return round(float(value), digits)
        return value
    except Exception:
        return value


def _df_records(df: Optional[pd.DataFrame], columns: list[str], n: int = 10) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    use_cols = [c for c in columns if c in df.columns]
    if not use_cols:
        return []
    out = df.head(n)[use_cols].copy()
    records = []
    for record in out.to_dict(orient="records"):
        records.append({k: _round_value(v) for k, v in record.items()})
    return records


def build_dispatch_context(
    *,
    best_plan: pd.Series | Dict[str, Any],
    reservoir_params: Dict[str, Any],
    best_result_df: Optional[pd.DataFrame] = None,
    summary_df: Optional[pd.DataFrame] = None,
    inflow_source_note: str = "",
) -> Dict[str, Any]:
    plan = dict(best_plan) if not isinstance(best_plan, dict) else dict(best_plan)

    flood_limit = _safe_float(reservoir_params.get("flood_limit_level", 120.0), 120.0)
    flood_high = _safe_float(reservoir_params.get("flood_high_level", 125.0), 125.0)
    downstream_safe = _safe_float(reservoir_params.get("downstream_safe_release", 600.0), 600.0)
    max_capacity = _safe_float(reservoir_params.get("max_release_capacity", 900.0), 900.0)

    max_level = _safe_float(plan.get("max_level", flood_limit), flood_limit)
    max_release = _safe_float(plan.get("max_release", 0.0), 0.0)

    process_summary: Dict[str, Any] = {}
    process_sample: list[dict[str, Any]] = []
    if best_result_df is not None and not best_result_df.empty:
        df = best_result_df.copy()
        level = df["water_level_m"].astype(float) if "water_level_m" in df else pd.Series(dtype=float)
        release = df["release_m3s"].astype(float) if "release_m3s" in df else pd.Series(dtype=float)
        inflow = df["inflow_m3s"].astype(float) if "inflow_m3s" in df else pd.Series(dtype=float)
        time = df["time_hour"].astype(float) if "time_hour" in df else pd.Series(range(len(df)))

        max_level_idx = level.idxmax() if len(level) else None
        max_release_idx = release.idxmax() if len(release) else None
        max_inflow_idx = inflow.idxmax() if len(inflow) else None

        process_summary = {
            "计算时段数": int(len(df)),
            "洪峰入流量_m3s": _round_value(inflow.max() if len(inflow) else None),
            "洪峰出现时间_h": _round_value(time.loc[max_inflow_idx] if max_inflow_idx is not None else None),
            "最高水位_m": _round_value(level.max() if len(level) else None),
            "最高水位出现时间_h": _round_value(time.loc[max_level_idx] if max_level_idx is not None else None),
            "最低水位_m": _round_value(level.min() if len(level) else None),
            "末时水位_m": _round_value(level.iloc[-1] if len(level) else None),
            "最大下泄_m3s": _round_value(release.max() if len(release) else None),
            "最大下泄出现时间_h": _round_value(time.loc[max_release_idx] if max_release_idx is not None else None),
            "超汛限水位时长_h": int((level > flood_limit).sum()) if len(level) else 0,
            "超防洪高水位时长_h": int((level > flood_high).sum()) if len(level) else 0,
            "触及或超过下游安全泄量时长_h": int((release >= downstream_safe * 0.999).sum()) if len(release) else 0,
            "入库总水量_m3": _round_value(inflow.sum() * 3600.0 if len(inflow) else None),
            "出库总水量_m3": _round_value(release.sum() * 3600.0 if len(release) else None),
            "最大泄量变化_m3s每小时": _round_value(abs(release.diff()).max() if len(release) > 1 else 0.0),
        }

        sample_cols = ["time_hour", "inflow_m3s", "release_m3s", "water_level_m", "storage_m3"]
        if len(df) <= 12:
            sample_df = df
        else:
            sample_df = df.iloc[sorted(set([0, len(df)//6, len(df)//3, len(df)//2, 2*len(df)//3, 5*len(df)//6, len(df)-1]))]
        process_sample = _df_records(sample_df, sample_cols, n=12)

    top_plan_cols = [
        "rank", "plan_name", "risk_level", "feasible_flag", "feasibility_note",
        "risk_score", "water_level_risk", "downstream_risk", "operation_smoothness_risk",
        "hard_constraint_penalty", "pre_release_start_hour", "target_control_level",
        "trigger_level", "max_allowed_release", "base_release", "max_level", "max_release",
        "flood_high_excess_m", "downstream_excess_m3s", "peak_reduction_rate",
    ]
    top_plans = _df_records(summary_df, top_plan_cols, n=12)

    risk_level_counts = {}
    feasible_count = None
    candidate_count = int(len(summary_df)) if summary_df is not None else None
    if summary_df is not None and not summary_df.empty:
        if "risk_level" in summary_df.columns:
            risk_level_counts = {str(k): int(v) for k, v in summary_df["risk_level"].value_counts().to_dict().items()}
        if "feasible_flag" in summary_df.columns:
            feasible_count = int((summary_df["feasible_flag"].astype(str) == "是").sum())

    risk_components = {
        "水位风险分": _round_value(plan.get("water_level_risk")),
        "下游风险分": _round_value(plan.get("downstream_risk")),
        "操作平稳性风险分": _round_value(plan.get("operation_smoothness_risk")),
        "末水位风险分": _round_value(plan.get("end_level_risk")),
        "削峰不足惩罚": _round_value(plan.get("peak_reduction_penalty")),
        "硬约束惩罚": _round_value(plan.get("hard_constraint_penalty")),
    }

    if feasible_count == 0:
        decision_type = "无可行常规调度方案"
        plan_label = "相对最小风险方案"
        decision_warning = "候选方案中没有方案同时满足防洪高水位、下游安全泄量和最大泄洪能力等硬约束。当前方案只能用于失败诊断和应急参考，禁止称为工程推荐方案。"
    elif str(plan.get("feasible_flag", "未知")) == "是":
        decision_type = "可行推荐"
        plan_label = "推荐预案"
        decision_warning = "当前方案来自满足硬约束的候选方案集合，可作为本轮计算下的推荐方案。"
    else:
        decision_type = "异常筛选结果"
        plan_label = "待复核方案"
        decision_warning = "存在满足硬约束方案数量与当前方案可行性不一致的情况，应复核筛选逻辑。"

    context = {
        "系统定位": "真实/典型来水驱动的水库防洪调度决策支持平台。系统以工程演算为核心，并结合评审生成模块形成完整说明。",
        "工程决策口径": {"决策类型": decision_type, "方案称谓": plan_label, "关键警告": decision_warning},
        "来水数据来源": inflow_source_note,
        "候选预案数量": candidate_count,
        "满足硬约束预案数量": feasible_count,
        "风险等级分布": risk_level_counts,
        "水库工程参数": {
            "死水位_m": _round_value(reservoir_params.get("dead_level")),
            "初始水位_m": _round_value(reservoir_params.get("initial_level")),
            "汛限水位_m": flood_limit,
            "防洪高水位_m": flood_high,
            "死库容_m3": _round_value(reservoir_params.get("dead_storage")),
            "水位每升高1m增加库容_m3每m": _round_value(reservoir_params.get("storage_per_meter")),
            "最大泄洪能力_m3s": max_capacity,
            "下游安全泄量_m3s": downstream_safe,
        },
        "推荐预案参数与结果": {
            "预案名称": str(plan.get("plan_name", "未知预案")),
            "风险等级": str(plan.get("risk_level", "未知")),
            "可行性": str(plan.get("feasible_flag", "未知")),
            "可行性说明": str(plan.get("feasibility_note", "")),
            "综合风险分": _round_value(plan.get("risk_score")),
            "预泄开始时间_h": _round_value(plan.get("pre_release_start_hour")),
            "目标控制水位_m": _round_value(plan.get("target_control_level")),
            "触发泄洪水位_m": _round_value(plan.get("trigger_level")),
            "最大允许下泄_m3s": _round_value(plan.get("max_allowed_release")),
            "基础下泄_m3s": _round_value(plan.get("base_release")),
            "最高水位_m": max_level,
            "超过汛限水位_m": _round_value(max(0.0, max_level - flood_limit)),
            "超过防洪高水位_m": _round_value(max(0.0, max_level - flood_high)),
            "最大下泄_m3s": max_release,
            "超过下游安全泄量_m3s": _round_value(max(0.0, max_release - downstream_safe)),
            "超过最大泄洪能力_m3s": _round_value(max(0.0, max_release - max_capacity)),
            "洪峰削减率_percent": _round_value(plan.get("peak_reduction_rate")),
        },
        "推荐预案分项风险构成": risk_components,
        "推荐预案逐时过程摘要": process_summary,
        "推荐预案逐时过程抽样": process_sample,
        "候选预案前12名对比": top_plans,
        "评分逻辑说明": {
            "原则": "综合风险分越低越优；先看硬约束，再看水位过程压力、下游压力、泄量平稳性、末水位和削峰效果。",
            "硬约束": "防洪高水位、下游安全泄量、最大泄洪能力；当候选预案未形成常规可行推荐时，输出相对风险较低方案并给出约束诊断。",
        },
    }
    return context


def generate_rule_based_review(context: Dict[str, Any]) -> str:
    """本地规则评审：控制篇幅，避免 AI 报告腔和绝对化表述。"""
    result = context.get("推荐预案参数与结果", {})
    params = context.get("水库工程参数", {})
    process = context.get("推荐预案逐时过程摘要", {})
    components = context.get("推荐预案分项风险构成", {})
    decision = context.get("工程决策口径", {})

    plan_name = result.get("预案名称", "未知预案")
    plan_label = decision.get("方案称谓", "推荐预案")
    feasible_count = context.get("满足硬约束预案数量")
    candidate_count = context.get("候选预案数量")
    risk_level = result.get("风险等级", "未知")
    feasible = result.get("可行性", "未知")

    max_level = _safe_float(result.get("最高水位_m"), 0.0)
    flood_limit = _safe_float(params.get("汛限水位_m"), 0.0)
    flood_high = _safe_float(params.get("防洪高水位_m"), 0.0)
    max_release = _safe_float(result.get("最大下泄_m3s"), 0.0)
    downstream_safe = _safe_float(params.get("下游安全泄量_m3s"), 0.0)
    risk_score = result.get("综合风险分", None)

    flood_limit_excess = max(0.0, max_level - flood_limit)
    flood_high_excess = max(0.0, max_level - flood_high)
    downstream_excess = max(0.0, max_release - downstream_safe)
    touch_hours = process.get("触及或超过下游安全泄量时长_h", 0)
    flood_limit_hours = process.get("超汛限水位时长_h", 0)
    end_level = process.get("末时水位_m", None)

    if feasible_count == 0 or feasible == "否":
        decision_sentence = (
            f"本轮共计算 {candidate_count} 套候选预案，但没有形成满足全部硬约束的工程推荐方案。"
            f"当前展示的 {plan_name} 只能作为相对风险较低的诊断方案，用于分析约束冲突来源。"
        )
    else:
        decision_sentence = (
            f"本轮共计算 {candidate_count} 套候选预案，其中 {feasible_count} 套满足硬约束。"
            f"{plan_name} 在可行方案中综合风险分较低，风险等级为{risk_level}，可作为本轮计算条件下的{plan_label}。"
        )

    if flood_high_excess > 0:
        level_sentence = (
            f"水位方面，最高水位为 {max_level:.2f} m，超过防洪高水位 {flood_high:.2f} m，"
            "说明水库侧安全约束未满足，应优先调整预泄和下泄控制参数。"
        )
    elif flood_limit_excess > 0:
        level_sentence = (
            f"水位方面，最高水位为 {max_level:.2f} m，高于汛限水位 {flood_limit:.2f} m "
            f"{flood_limit_excess:.2f} m，但低于防洪高水位 {flood_high:.2f} m。"
            f"这表示洪水过程中占用了一部分防洪库容，超汛限持续约 {flood_limit_hours} h，在设定约束下属于可控范围。"
        )
    else:
        level_sentence = (
            f"水位方面，最高水位为 {max_level:.2f} m，未超过汛限水位 {flood_limit:.2f} m，"
            "水库侧防洪压力较小。"
        )

    if downstream_excess > 0:
        downstream_sentence = (
            f"下游方面，最大下泄为 {max_release:.2f} m³/s，超过下游安全泄量 {downstream_safe:.2f} m³/s，"
            "需要调整方案或配套下游预警。"
        )
    elif downstream_safe > 0 and abs(max_release - downstream_safe) <= max(1.0, 0.01 * downstream_safe):
        downstream_sentence = (
            f"下游方面，最大下泄为 {max_release:.2f} m³/s，未超过下游安全泄量 {downstream_safe:.2f} m³/s，"
            f"但已接近控制上限，触及或接近上限的时段约 {touch_hours} h，说明主要风险集中在下游长时间承压。"
        )
    else:
        downstream_sentence = (
            f"下游方面，最大下泄为 {max_release:.2f} m³/s，低于下游安全泄量 {downstream_safe:.2f} m³/s，"
            "下游流量约束仍有一定余量。"
        )

    strategy_sentence = (
        f"调度策略上，该方案采用 {result.get('预泄开始时间_h')} h 开始预泄、"
        f"目标控制水位 {result.get('目标控制水位_m')} m、触发泄洪水位 {result.get('触发泄洪水位_m')} m、"
        f"最大允许下泄 {result.get('最大允许下泄_m3s')} m³/s 的控制方式。"
        "其核心思路是在洪峰到达前预留库容，同时将下泄流量控制在设定下游约束内。"
    )

    comp_items = []
    for key in ["水位风险分", "下游风险分", "操作平稳性风险分", "削峰不足惩罚", "硬约束惩罚"]:
        val = components.get(key)
        if val is not None:
            comp_items.append(f"{key}{val}")
    comp_sentence = "；".join(comp_items[:5]) if comp_items else "分项风险数据未完整输出"

    end_sentence = ""
    if end_level is not None:
        end_sentence = f"计算末水位约为 {end_level} m，可作为判断后续库容恢复情况的参考。"

    return "\n\n".join([
        f"## 水库防洪调度工程评审意见（{plan_label}：{plan_name}）",
        decision_sentence,
        level_sentence,
        downstream_sentence,
        strategy_sentence,
        f"从分项风险看，本方案的风险构成为：{comp_sentence}。{end_sentence}",
        "综合来看，本方案在当前来水过程和给定工程参数下具有较好的防洪调度表现。后续可增加不同初始水位、不同下游安全泄量和更大洪水情景下的复算，进一步检验方案适用范围。工程评审文字基于结构化计算结果自动生成，用于形成可读的方案说明。",
    ])


def build_llm_prompt(context: Dict[str, Any], user_question: str = "") -> str:
    context_json = json.dumps(context, ensure_ascii=False, indent=2, default=str)
    return f"""
你是一名严谨的水库防洪调度工程评审专家。请基于下面完整的结构化调度结果进行工程评审，不要只看几个指标。

必须遵守：
1. 明确区分“工程计算结论”和“辅助分析建议”；
2. 如果“满足硬约束预案数量”为0，禁止使用“推荐方案、可采用、合理推荐”等表述，只能称为“相对最小风险方案/失败诊断方案/应急参考方案”；
3. 如果当前方案不满足硬约束，必须直接说明“不代表可直接采用”；
4. 采用稳健、工程化表述，突出工程计算结果和风险复核；
5. 重点利用：水库工程参数、推荐方案过程摘要、分项风险构成、前12名候选方案对比、评分逻辑；
6. 输出中文，适合课程设计展示，控制在600字以内；
7. 不使用“绝对安全、可直接实施、堤防不致决溢、完全可靠、绝对依据”等绝对化表述；
8. 不写八股式长报告，优先用5—7个自然段讲清楚方案是否满足硬约束、主要风险来源和复算建议。

完整调度上下文如下：
{context_json}

用户补充评审要求：
{user_question or "无"}
""".strip()


def generate_online_llm_review(
    context: Dict[str, Any],
    user_question: str = "",
    api_key: Optional[str] = None,
    model: str = "deepseek-v4-pro",
    provider: str = "deepseek",
) -> str:
    provider = (provider or "deepseek").lower().strip()
    prompt = build_llm_prompt(context, user_question)

    from openai import OpenAI

    if provider == "deepseek":
        key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        if not key:
            raise RuntimeError("未检测到 DEEPSEEK_API_KEY。")
        client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model=model or "deepseek-v4-pro",
            messages=[
                {"role": "system", "content": "你是一名严谨的水库防洪调度工程评审专家，必须基于结构化数据逐项评审。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.15,
        )
        return response.choices[0].message.content or ""

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("未检测到 OPENAI_API_KEY。")

    client = OpenAI(api_key=key)
    response = client.responses.create(model=model or "gpt-4.1-mini", input=prompt)
    if hasattr(response, "output_text") and response.output_text:
        return response.output_text
    try:
        return response.output[0].content[0].text
    except Exception:
        return str(response)


def generate_review(
    context: Dict[str, Any],
    *,
    user_question: str = "",
    use_online_llm: bool = False,
    api_key: Optional[str] = None,
    model: str = "deepseek-v4-pro",
    provider: str = "deepseek",
) -> str:
    if use_online_llm:
        try:
            return generate_online_llm_review(
                context=context,
                user_question=user_question,
                api_key=api_key,
                model=model,
                provider=provider,
            )
        except Exception as exc:
            return (
                "### 在线大模型暂未启用，已自动切换为本地规则评审\n\n"
                f"> 回退原因：{exc}\n\n"
                + generate_rule_based_review(context)
            )
    return generate_rule_based_review(context)
