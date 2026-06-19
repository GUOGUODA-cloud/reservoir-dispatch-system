import base64
from pathlib import Path
from urllib.parse import unquote
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.scenario import generate_inflow_scenario
from src.plans import generate_dispatch_plans
from src.evaluation import batch_evaluate_plans
from src.data_loader import load_folsom_real_data, extract_real_inflow_window
from src.exporter import export_dispatch_results
from src.ml_model import build_ml_training_samples, train_random_forest_risk_model
from src.ml_model import generate_feature_explanation

try:
    from visualization_3d import create_enhanced_reservoir_3d, create_level_animation_3d
except Exception:
    create_enhanced_reservoir_3d = None
    create_level_animation_3d = None

try:
    from review_engine import build_dispatch_context, generate_review
except Exception:
    build_dispatch_context = None
    generate_review = None


# =========================================================
# 0. 页面基础配置
# =========================================================

st.set_page_config(
    page_title="真实水库数据驱动的防洪调度决策支持平台",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).parent
Path("outputs").mkdir(exist_ok=True)


# =========================================================
# 1. 通用工具函数
# =========================================================

def local_image_to_data_uri(image_path: str) -> str:
    """将本地图片转换为 base64 data URI，供首页组件作为背景图使用。"""
    path = Path(image_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        return ""

    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"

    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{encoded}"


def get_hero_image_uri() -> str:
    """兼容 png / jpg 两种命名，优先读取 assets/reservoir_hero.png。"""
    candidates = [
        "assets/reservoir_hero.png",
        "assets/reservoir_hero.jpg",
        "assets/reservoir_hero.jpeg",
    ]
    for image_path in candidates:
        uri = local_image_to_data_uri(image_path)
        if uri:
            return uri
    return ""


def get_query_page(default_page: str = "首页总览") -> str:
    """读取 URL 参数中的 page，用于首页按钮跳转。"""
    try:
        value = st.query_params.get("page", default_page)
    except Exception:
        value = st.experimental_get_query_params().get("page", [default_page])

    if isinstance(value, list):
        value = value[0] if value else default_page

    value = unquote(str(value))
    return value if value in PAGES else default_page




def go_to_page(target_page: str):
    """
    首页原生按钮跳转页面。
    不能在 sidebar radio 创建之后直接改 page_selector，所以先写入 _pending_page，
    下一次 rerun 在 radio 创建前同步。
    """
    if target_page not in PAGES:
        target_page = "首页总览"

    st.session_state["_pending_page"] = target_page

    try:
        st.query_params["page"] = target_page
    except Exception:
        try:
            st.experimental_set_query_params(page=target_page)
        except Exception:
            pass

    try:
        st.rerun()
    except Exception:
        st.experimental_rerun()


def save_dispatch_to_state(
    *,
    inflow_df: pd.DataFrame,
    real_window_df,
    inflow_source_note: str,
    plans_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    all_results: dict,
    best_plan: pd.Series,
    best_result_df: pd.DataFrame,
    best_plan_show: pd.DataFrame,
    reservoir_params: dict,
    decision_status: dict | None = None,
):
    """将调度演算结果存入 session_state，便于跨页面读取。"""
    st.session_state["inflow_df"] = inflow_df
    st.session_state["real_window_df"] = real_window_df
    st.session_state["inflow_source_note"] = inflow_source_note
    st.session_state["plans_df"] = plans_df
    st.session_state["summary_df"] = summary_df
    st.session_state["all_results"] = all_results
    st.session_state["best_plan"] = best_plan
    st.session_state["best_result_df"] = best_result_df
    st.session_state["best_plan_show"] = best_plan_show
    st.session_state["reservoir_params"] = reservoir_params
    st.session_state["decision_status"] = decision_status or {
        "is_feasible_recommendation": True,
        "decision_type": "可行推荐",
        "plan_label": "推荐预案",
        "candidate_count": len(summary_df) if summary_df is not None else None,
        "feasible_count": None,
        "decision_note": "",
    }


def has_dispatch_result() -> bool:
    return (
        "summary_df" in st.session_state
        and "best_result_df" in st.session_state
        and "best_plan" in st.session_state
    )



FEATURE_NAME_CN = {
    "initial_level": "初始水位",
    "flood_limit_level": "汛限水位",
    "flood_high_level": "防洪高水位",
    "max_allowed_release": "最大允许下泄流量",
    "window_total_inflow": "窗口总入库水量",
    "window_mean_inflow": "窗口平均入库流量",
    "window_max_inflow": "窗口最大入库流量",
    "base_release": "基础下泄流量",
    "downstream_safe_release": "下游安全泄量",
    "max_release_capacity": "最大泄洪能力",
    "target_control_level": "目标控制水位",
    "trigger_level": "触发泄洪水位",
    "pre_release_start_hour": "预泄开始时间",
}


def cn_feature_name(name: str) -> str:
    """把机器学习特征名转换成中文展示名。"""
    return FEATURE_NAME_CN.get(str(name), str(name))


def localize_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """把含 feature 字段的表格转换为中文展示。"""
    out = df.copy()
    if "feature" in out.columns:
        out["feature"] = out["feature"].map(cn_feature_name)
        out = out.rename(columns={"feature": "影响因素"})
    if "importance" in out.columns:
        out = out.rename(columns={"importance": "特征重要性"})
    if "explanation" in out.columns:
        out = out.rename(columns={"explanation": "工程解释"})
    return out



COLUMN_NAME_CN = {
    # 通用
    "date": "日期",
    "time": "时间",
    "time_hour": "时间/h",
    "hour": "时刻/h",

    # 真实数据
    "inflow_cfs": "入库流量/(ft³/s)",
    "release_cfs": "出库流量/(ft³/s)",
    "inflow_m3s": "入库流量/(m³/s)",
    "release_m3s": "出库流量/(m³/s)",
    "elevation_ft": "水位/(ft)",
    "elevation_m": "水位/m",

    # 调度过程
    "water_level_m": "水位/m",
    "storage_m3": "库容/m³",
    "planned_release_m3s": "计划下泄流量/(m³/s)",
    "actual_release_m3s": "实际下泄流量/(m³/s)",
    "spill_release_m3s": "泄洪流量/(m³/s)",
    "inflow_volume_m3": "入库水量/m³",
    "release_volume_m3": "出库水量/m³",

    # 方案参数
    "plan_id": "预案编号",
    "plan_name": "预案名称",
    "pre_release_start_hour": "预泄开始时间/h",
    "pre_release_duration_hour": "预泄持续时间/h",
    "target_control_level": "目标控制水位/m",
    "trigger_level": "触发泄洪水位/m",
    "max_allowed_release": "最大允许下泄流量/(m³/s)",
    "base_release": "基础下泄流量/(m³/s)",

    # 风险评价
    "max_level": "最高水位/m",
    "max_release": "最大下泄流量/(m³/s)",
    "end_level": "末时水位/m",
    "exceed_flood_limit_hours": "超汛限水位时长/h",
    "exceed_flood_high_hours": "超防洪高水位时长/h",
    "exceed_downstream_safe_hours": "超下游安全泄量时长/h",
    "peak_reduction_rate": "洪峰削减率/%",
    "risk_score": "综合风险分",
    "risk_level": "风险等级",


    "rank": "排序",
    "max_inflow": "最大入库流量/(m³/s)",
    "min_level": "最低水位/m",
    "mean_level": "平均水位/m",
    "flood_limit_excess_m": "超汛限幅度/m",
    "flood_high_excess_m": "超防洪高水位幅度/m",
    "downstream_excess_m3s": "超下游安全泄量/(m³/s)",
    "capacity_excess_m3s": "超最大泄洪能力/(m³/s)",
    "flood_limit_hours": "超汛限水位时长/h",
    "flood_high_hours": "超防洪高水位时长/h",
    "downstream_safe_hours": "触及/超过下游安全泄量时长/h",
    "level_area_above_limit_mh": "超汛限水位面积/(m·h)",
    "level_area_above_high_mh": "超防洪高水位面积/(m·h)",
    "water_level_risk": "水位风险分",
    "downstream_risk": "下游风险分",
    "operation_smoothness_risk": "操作平稳性风险分",
    "end_level_risk": "末水位风险分",
    "peak_reduction_penalty": "削峰不足惩罚",
    "hard_constraint_penalty": "硬约束惩罚",
    "feasible_flag": "是否满足硬约束",
    "feasibility_note": "可行性说明",

    # 机器学习
    "start_date": "窗口开始日期",
    "end_date": "窗口结束日期",
    "window_max_inflow": "窗口最大入库流量/(m³/s)",
    "window_mean_inflow": "窗口平均入库流量/(m³/s)",
    "window_total_inflow": "窗口总入库水量",
    "window_id": "窗口编号",
    "risk_level": "风险等级",
    "feature": "影响因素",
    "feature_cn": "影响因素",
    "importance": "特征重要性",
    "explanation": "工程解释",
    "label": "标签",
    "count": "数量",
    "prediction": "预测结果",
    "true_label": "真实等级",
    "pred_label": "预测等级",
    "sample_count": "样本数",
}


def localize_display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    用于页面展示的表格中文化：
    只改显示列名，不改变原始数据，不影响后续计算。

    注意：
    部分表格里可能同时存在英文列和已经中文化的列，例如：
    exceed_flood_high_hours -> 超防洪高水位时长/h
    以及原本就叫“超防洪高水位时长/h”的列。
    如果直接 rename，会产生重复列名，Streamlit/pyarrow 会报：
    ValueError: Duplicate column names found。
    所以这里在中文化之后自动去重：重复列名加“（2）”“（3）”。
    """
    if df is None:
        return df

    out = df.copy()
    renamed_cols = [COLUMN_NAME_CN.get(str(col), str(col)) for col in out.columns]

    seen = {}
    unique_cols = []
    for col in renamed_cols:
        if col not in seen:
            seen[col] = 1
            unique_cols.append(col)
        else:
            seen[col] += 1
            unique_cols.append(f"{col}（{seen[col]}）")

    out.columns = unique_cols
    return out


def render_page_header(title: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">RESERVOIR DISPATCH PLATFORM</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_result_notice(target_page: str = "调度计算"):
    st.warning("当前还没有调度演算结果。请先进入“调度计算”页面，点击运行批量调度演算。")
    if st.button(f"➡️ 前往 {target_page}", use_container_width=True, key=f"go_empty_{target_page}"):
        go_to_page(target_page)


def render_info_card(title: str, body: str, icon: str = "📌"):
    """统一的浅色说明卡片，专门用于解释模型逻辑。"""
    st.markdown(
        f"""
        <div class="logic-card">
            <div class="logic-card-title">{icon} {title}</div>
            <div class="logic-card-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_logic_step_cards(steps: list[tuple[str, str, str]]):
    """横向展示系统计算流程，避免用户觉得是黑箱。"""
    cols = st.columns(len(steps))
    for col, (idx, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-index">{idx}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_scheme_generation_explainer(reservoir_params: dict | None = None):
    """说明 96 套候选方案从哪里来。"""
    downstream_safe = _safe_num((reservoir_params or {}).get("downstream_safe_release"), 700.0)
    scheme_df = pd.DataFrame([
        {"调度参数": "预泄开始时间", "取值": "0、6、12、18 h", "工程含义": "洪水起涨前或起涨初期从何时开始预泄腾库"},
        {"调度参数": "目标控制水位", "取值": "119、120 m", "工程含义": "预泄阶段希望把库水位压到的控制目标"},
        {"调度参数": "触发泄洪水位", "取值": "119.5、120 m", "工程含义": "水位达到该阈值后开始加大下泄"},
        {"调度参数": "最大允许下泄流量", "取值": f"{0.8 * downstream_safe:.0f}、{1.0 * downstream_safe:.0f}、{1.1 * downstream_safe:.0f} m³/s", "工程含义": "在方案层面限制下泄上限，兼顾水库安全和下游承载能力"},
        {"调度参数": "基础下泄流量", "取值": f"{0.1 * downstream_safe:.0f}、{0.2 * downstream_safe:.0f} m³/s", "工程含义": "未触发大流量泄洪前维持的常规下泄"},
    ])

    render_info_card(
        "96 套候选预案生成规则",
        "系统围绕 5 类调度参数设置若干工程上可解释的取值，再进行全组合试算："
        "<b>4 × 2 × 2 × 3 × 2 = 96 套</b>。由此形成可复核、可比较的多方案比选库。",
        "🧩",
    )
    st.dataframe(scheme_df, use_container_width=True, hide_index=True)


def render_balance_and_scoring_explainer():
    """说明逐时演算与综合评分。"""
    st.markdown(
        """
        <div class="formula-card">
            <div class="formula-title">⚙️ 逐时水量平衡演算</div>
            <div class="formula-line">V<sub>t+1</sub> = V<sub>t</sub> + (Q<sub>in,t</sub> − Q<sub>out,t</sub>) × Δt</div>
            <div class="formula-desc">每套方案都会逐小时计算库容、水位和下泄过程；推荐结果综合采用过程演算结果和多指标风险评价。</div>
            <div class="formula-title second">📊 综合风险分构成</div>
            <div class="formula-line small">综合风险分 = 水位风险 + 下游风险 + 操作平稳性风险 + 末水位风险 + 削峰不足惩罚 + 硬约束惩罚</div>
            <div class="formula-desc">分数越低表示在当前来水和工程参数下越优；但排序前必须先检查硬约束。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    scoring_df = pd.DataFrame([
        {"评分项": "水位风险", "主要依据": "最高水位、超汛限幅度、超汛限持续时间、是否突破防洪高水位", "含义": "反映水库侧防洪压力"},
        {"评分项": "下游风险", "主要依据": "最大下泄、接近/超过下游安全泄量的程度和持续时间", "含义": "反映下游河道承压程度"},
        {"评分项": "操作平稳性风险", "主要依据": "相邻时段下泄流量变化幅度、下泄过程波动", "含义": "反映闸门启闭和下游响应是否平稳"},
        {"评分项": "末水位风险", "主要依据": "计算结束时水位是否仍偏高，是否影响后续来水调度", "含义": "反映后续防洪库容恢复情况"},
        {"评分项": "削峰不足惩罚", "主要依据": "洪峰削减率是否偏低", "含义": "反映水库对入库洪峰的削减效果"},
        {"评分项": "硬约束惩罚", "主要依据": "是否超过防洪高水位、下游安全泄量、最大泄洪能力", "含义": "安全底线，突破后显著加分并判为不可行"},
    ])
    st.dataframe(scoring_df, use_container_width=True, hide_index=True)


def render_decision_logic_explainer(reservoir_params: dict | None = None):
    """集中解释方案推荐主线。"""
    render_logic_step_cards([
        ("01", "生成方案库", "由预泄时机、水位阈值和下泄控制参数组合形成 96 套候选方案。"),
        ("02", "逐时演算", "每套方案按水量平衡计算水位、库容、入库和下泄过程。"),
        ("03", "硬约束筛选", "先检查防洪高水位、下游安全泄量和最大泄洪能力。"),
        ("04", "风险排序", "只在可行方案中按综合风险分排序，分数越低越优。"),
    ])
    with st.expander("展开查看：96 套方案如何生成、综合风险分如何计算", expanded=False):
        render_scheme_generation_explainer(reservoir_params)
        render_balance_and_scoring_explainer()


def render_best_plan_reason(best_plan: pd.Series, decision_status: dict, reservoir_params: dict):
    """解释为什么当前方案会被选中。"""
    plan_label = decision_status.get("plan_label", "推荐预案")
    feasible_count = decision_status.get("feasible_count", "-")
    candidate_count = decision_status.get("candidate_count", "-")
    flood_high = _safe_num(reservoir_params.get("flood_high_level"), 125.0)
    flood_limit = _safe_num(reservoir_params.get("flood_limit_level"), 120.0)
    downstream_safe = _safe_num(reservoir_params.get("downstream_safe_release"), 700.0)
    max_level = _safe_num(best_plan.get("max_level"), 0.0)
    max_release = _safe_num(best_plan.get("max_release"), 0.0)

    if max_level > flood_limit and max_level <= flood_high:
        level_note = f"最高水位 {max_level:.2f} m 短时超过汛限水位 {flood_limit:.2f} m，但低于防洪高水位 {flood_high:.2f} m，表示占用部分防洪库容进行滞洪削峰。"
    elif max_level <= flood_limit:
        level_note = f"最高水位 {max_level:.2f} m 未超过汛限水位 {flood_limit:.2f} m，水库侧余量较充足。"
    else:
        level_note = f"最高水位 {max_level:.2f} m 超过防洪高水位 {flood_high:.2f} m，说明当前方案不满足水库侧硬约束。"

    if max_release <= downstream_safe:
        release_note = f"最大下泄 {max_release:.2f} m³/s 未超过下游安全泄量 {downstream_safe:.2f} m³/s。若二者接近，说明下游侧余量较小。"
    else:
        release_note = f"最大下泄 {max_release:.2f} m³/s 超过下游安全泄量 {downstream_safe:.2f} m³/s，需判为下游约束风险。"

    html_body = (
        f"本轮共计算 <b>{candidate_count}</b> 套候选方案，其中 <b>{feasible_count}</b> 套满足硬约束。"
        f"当前输出的 <b>{plan_label} {best_plan.get('plan_name', '')}</b> 是在满足硬约束的方案中，"
        f"按综合风险分从低到高排序得到的代表方案。<br>"
        f"<b>水位判断：</b>{level_note}<br>"
        f"<b>下游判断：</b>{release_note}<br>"
        f"<b>注意：</b>若多套方案风险分相同或非常接近，应理解为“最优方案簇”，当前方案是其中的代表方案，不宜表述为唯一最优。"
    )
    render_info_card("为什么选择当前方案", html_body, "✅")

    component_cols = [
        "water_level_risk", "downstream_risk", "operation_smoothness_risk",
        "end_level_risk", "peak_reduction_penalty", "hard_constraint_penalty", "risk_score"
    ]
    rows = []
    label_map = {
        "water_level_risk": "水位风险",
        "downstream_risk": "下游风险",
        "operation_smoothness_risk": "操作平稳性风险",
        "end_level_risk": "末水位风险",
        "peak_reduction_penalty": "削峰不足惩罚",
        "hard_constraint_penalty": "硬约束惩罚",
        "risk_score": "综合风险分",
    }
    for col in component_cols:
        if col in best_plan:
            rows.append({"风险分项": label_map[col], "分值": round(_safe_num(best_plan.get(col)), 3)})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_ml_explainer():
    """解释随机森林的训练对象和边界。"""
    render_info_card(
        "随机森林识别风险等级形成规律",
        "输入特征包括真实来水窗口统计量、水库运行状态和调度预案参数；输出标签为该组合经过水量平衡演算和风险规则评价后的低/中/高风险等级。"
        "该模块用于汇总主控风险因素，并与调度计算结果共同形成“计算—识别—解释”的展示闭环。",
        "🤖",
    )
    render_logic_step_cards([
        ("A", "构造样本", "真实来水窗口 × 初始水位/泄洪能力/安全泄量 × 96 套预案。"),
        ("B", "工程打标", "每组样本先跑水量平衡，再按风险评分规则得到风险等级。"),
        ("C", "训练模型", "随机森林学习输入条件与风险等级之间的对应关系。"),
        ("D", "解释因素", "输出特征重要性，用于说明主控风险来源。"),
    ])


def render_review_report_box(review_text: str):
    """工程评审报告浅底深字显示，避免白字压背景看不清。"""
    safe_text = html.escape(str(review_text)).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="review-report-box">
            {safe_text}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_glass_plotly_style(fig: go.Figure) -> go.Figure:
    """
    图表最终可读版（只解决可见性）：
    图表内部不再透明，统一改成实体浅底 + 深色文字 + 高对比曲线。
    页面玻璃风保留在外层卡片，图表本体优先保证能看清。
    """
    strong_colors = [
        "#1E63FF", "#F05A28", "#15A05D", "#8E44AD",
        "#D81B60", "#00838F", "#F39C12", "#34495E"
    ]

    for i, trace in enumerate(fig.data):
        color = strong_colors[i % len(strong_colors)]
        trace_type = getattr(trace, "type", "")
        try:
            if trace_type in ("scatter", "scattergl"):
                if hasattr(trace, "line") and trace.line is not None:
                    trace.line.color = color
                    trace.line.width = max((trace.line.width or 0), 3.2)
                if hasattr(trace, "marker") and trace.marker is not None:
                    trace.marker.color = color
                    trace.marker.opacity = 1.0
                    if getattr(trace.marker, "size", None) is None:
                        trace.marker.size = 7
                trace.opacity = 1.0
            elif trace_type == "bar":
                trace.marker.color = color
                trace.marker.opacity = 0.95
                trace.opacity = 1.0
            elif trace_type == "heatmap":
                trace.opacity = 1.0
            elif trace_type in ("surface", "mesh3d", "scatter3d"):
                if getattr(trace, "opacity", None) is not None and trace.opacity < 0.78:
                    trace.opacity = 0.84
        except Exception:
            pass

    fig.update_layout(
        template="plotly_white",
        colorway=strong_colors,
        paper_bgcolor="#F7FAFD",
        plot_bgcolor="#F7FAFD",
        font=dict(color="#10283A", family="Microsoft YaHei, SimHei, Arial", size=15),
        legend=dict(
            bgcolor="rgba(247,250,253,0.98)",
            bordercolor="rgba(110,130,150,0.45)",
            borderwidth=1,
            font=dict(color="#10283A", size=14),
        ),
        margin=dict(l=70, r=42, t=64, b=64),
    )

    try:
        fig.update_xaxes(
            showgrid=True,
            gridcolor="rgba(115,135,155,0.26)",
            zeroline=False,
            linecolor="rgba(70,90,110,0.55)",
            tickfont=dict(color="#10283A", size=14),
            title_font=dict(color="#10283A", size=16),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(115,135,155,0.26)",
            zeroline=False,
            linecolor="rgba(70,90,110,0.55)",
            tickfont=dict(color="#10283A", size=14),
            title_font=dict(color="#10283A", size=16),
        )
    except Exception:
        pass

    try:
        fig.update_scenes(
            bgcolor="#F7FAFD",
            xaxis=dict(showbackground=True, backgroundcolor="#F7FAFD", gridcolor="rgba(115,135,155,0.30)", color="#10283A", title_font=dict(color="#10283A", size=15), tickfont=dict(color="#10283A", size=13)),
            yaxis=dict(showbackground=True, backgroundcolor="#F7FAFD", gridcolor="rgba(115,135,155,0.30)", color="#10283A", title_font=dict(color="#10283A", size=15), tickfont=dict(color="#10283A", size=13)),
            zaxis=dict(showbackground=True, backgroundcolor="#F7FAFD", gridcolor="rgba(115,135,155,0.30)", color="#10283A", title_font=dict(color="#10283A", size=15), tickfont=dict(color="#10283A", size=13)),
        )
    except Exception:
        pass


    # Plotly 保险修复：
    # 如果图没有主动设置标题，不允许前端显示 "undefined"。
    try:
        current_title = fig.layout.title.text
        if current_title is None or str(current_title).strip().lower() == "undefined":
            fig.update_layout(title=dict(text=""))
        else:
            fig.update_layout(
                title=dict(
                    text=current_title,
                    font=dict(
                        color="#10283A",
                        family="Microsoft YaHei, SimHei, Arial",
                        size=20,
                    )
                )
            )
    except Exception:
        fig.update_layout(title=dict(text=""))

    return fig


# =========================================================
# 2. 全局 CSS
# =========================================================

def inject_global_css():
    """
    最终显示收口版：
    - 清掉前面多轮玻璃 CSS 的互相覆盖；
    - 左侧导航固定深色，不再被右侧浅色面板样式污染；
    - 右侧面板统一为“半透明但偏实”的浅灰蓝磨砂卡；
    - 图表绘图区更实，坐标、曲线、图例可读；
    - 输入框统一透明度，避免左白右灰；
    - 保留极轻微底部水面动效，但不覆盖图表和表格。
    """
    bg_uri = get_hero_image_uri()
    if bg_uri:
        app_bg = (
            "linear-gradient(90deg, rgba(2,16,29,0.52) 0%, "
            "rgba(2,20,34,0.28) 38%, rgba(4,32,52,0.06) 70%, "
            "rgba(4,32,52,0.00) 100%), "
            f'url("{bg_uri}")'
        )
    else:
        app_bg = "linear-gradient(120deg, #061A2B 0%, #0A3558 60%, #DDF6FF 100%)"

    css = """
<style>
:root {
    --sidebar-bg: rgba(7, 25, 39, 0.86);
    --sidebar-card: rgba(255, 255, 255, 0.075);
    --sidebar-card-hover: rgba(91, 210, 255, 0.14);
    --sidebar-border: rgba(130, 210, 245, 0.17);

    --panel-bg: rgba(236, 242, 247, 0.76);
    --panel-bg-strong: rgba(244, 248, 252, 0.92);
    --panel-border: rgba(255, 255, 255, 0.64);

    --input-bg: rgba(246, 249, 251, 0.93);
    --input-button-bg: rgba(232, 238, 244, 0.92);
    --input-border: rgba(190, 204, 216, 0.88);

    --text-dark: rgba(22, 39, 54, 0.98);
    --text-soft-dark: rgba(48, 68, 84, 0.92);
    --text-light: rgba(245, 252, 255, 0.96);
}

/* ===== 全局水库背景 ===== */
.stApp {
    background-image: __APP_BG__;
    background-size: cover;
    background-position: center center;
    background-attachment: fixed;
    overflow-x: hidden;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stHeader"] {
    height: 2.1rem !important;
}

.block-container {
    position: relative;
    z-index: 10;
    max-width: 1500px !important;
    padding-top: 0.9rem !important;
    padding-bottom: 5rem !important;
}

/* ===== 底部极轻微水面动效：只做氛围，不盖住内容 ===== */
.subtle-water-line {
    position: fixed;
    left: 320px;
    right: 0;
    bottom: 0;
    height: 96px;
    z-index: 2;
    pointer-events: none;
    overflow: hidden;
    opacity: 0.42;
    mix-blend-mode: screen;
}

.subtle-water-line::before,
.subtle-water-line::after {
    content: "";
    position: absolute;
    left: -12%;
    width: 124%;
    border-radius: 50% 50% 0 0;
    filter: blur(0.7px);
}

.subtle-water-line::before {
    bottom: -62px;
    height: 112px;
    background:
        radial-gradient(ellipse at 50% 0%,
            rgba(255, 255, 255, 0.56) 0%,
            rgba(155, 230, 255, 0.22) 26%,
            rgba(80, 190, 230, 0.00) 72%);
    animation: softWaterA 12s ease-in-out infinite;
}

.subtle-water-line::after {
    bottom: -74px;
    height: 132px;
    background:
        radial-gradient(ellipse at 50% 0%,
            rgba(230, 250, 255, 0.48) 0%,
            rgba(125, 215, 245, 0.18) 30%,
            rgba(80, 190, 230, 0.00) 76%);
    animation: softWaterB 15s ease-in-out infinite;
}

@keyframes softWaterA {
    0%   { transform: translateY(18px) scaleX(0.95); opacity: 0.18; }
    45%  { transform: translateY(-10px) scaleX(1.05); opacity: 0.38; }
    100% { transform: translateY(18px) scaleX(0.95); opacity: 0.18; }
}

@keyframes softWaterB {
    0%   { transform: translateY(24px) scaleX(1.03); opacity: 0.14; }
    50%  { transform: translateY(-7px) scaleX(0.98); opacity: 0.30; }
    100% { transform: translateY(24px) scaleX(1.03); opacity: 0.14; }
}

/* ===== 左侧导航：固定深色，不参与浅色玻璃 ===== */
[data-testid="stSidebar"] {
    width: 320px !important;
    min-width: 320px !important;
    max-width: 320px !important;
    background: var(--sidebar-bg) !important;
    border-right: 1px solid rgba(130, 210, 245, 0.18) !important;
    box-shadow: 16px 0 42px rgba(0, 20, 38, 0.20) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
    z-index: 100 !important;
}

[data-testid="stSidebar"] > div {
    background: transparent !important;
}

[data-testid="stSidebar"] * {
    color: rgba(240, 248, 252, 0.96) !important;
    line-height: 1.45 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    white-space: normal !important;
    word-break: keep-all !important;
    line-height: 1.7 !important;
    font-size: 13px !important;
    color: rgba(220, 236, 244, 0.82) !important;
    text-shadow: none !important;
}

/* 侧边栏 radio 外层清空，防止出现浅色大框 */
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadio"] > div,
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    min-height: 46px !important;
    padding: 10px 14px !important;
    margin: 8px 0 !important;
    border-radius: 14px !important;
    background: var(--sidebar-card) !important;
    border: 1px solid var(--sidebar-border) !important;
    box-shadow: none !important;
    transition: all 0.18s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: var(--sidebar-card-hover) !important;
    border-color: rgba(130, 220, 255, 0.30) !important;
}

[data-testid="stSidebar"] div[role="radiogroup"] label span,
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 16px !important;
    font-weight: 750 !important;
    color: rgba(245, 252, 255, 0.96) !important;
}

/* 左侧状态提示单独处理 */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    margin-top: 18px !important;
    background: rgba(206, 232, 226, 0.88) !important;
    border: 1px solid rgba(255,255,255,0.50) !important;
    border-radius: 18px !important;
    box-shadow: none !important;
    backdrop-filter: blur(8px) !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: rgba(22, 45, 54, 0.96) !important;
    text-shadow: none !important;
}

/* ===== 页面普通标题：白色，压在背景上仍清楚 ===== */
h1, h2, h3, h4, h5, h6 {
    color: rgba(248, 252, 255, 0.98) !important;
    text-shadow: 0 4px 22px rgba(0, 18, 34, 0.42) !important;
}

p, li, label, .stMarkdown {
    color: rgba(241, 251, 255, 0.94);
}

/* ===== 页面标题卡：浅色磨砂 + 深色文字 ===== */
.page-header {
    margin: 0.35rem 0 1.0rem 0;
    padding: 20px 24px 18px 24px;
    border-radius: 22px;
    background: var(--panel-bg);
    border: 1px solid var(--panel-border);
    backdrop-filter: blur(10px) saturate(120%);
    -webkit-backdrop-filter: blur(10px) saturate(120%);
    box-shadow: 0 16px 42px rgba(0, 24, 42, 0.14);
}

.page-header,
.page-header * {
    color: var(--text-dark) !important;
    fill: var(--text-dark) !important;
    text-shadow: none !important;
}

.page-header .page-kicker {
    font-size: 12px;
    letter-spacing: 1.6px;
    font-weight: 900;
    margin-bottom: 6px;
    color: var(--text-soft-dark) !important;
}

.page-header h1 {
    margin: 0 !important;
    font-size: 34px !important;
    line-height: 1.16 !important;
}

.page-header p {
    margin: 8px 0 0 0 !important;
    max-width: 980px;
    color: var(--text-soft-dark) !important;
    line-height: 1.75;
}

/* ===== 首页专用：大标题仍保持白色，卡片更清晰 ===== */
.home-spacer {
    height: 7.2vh;
}

.home-title-text h1 {
    font-size: clamp(38px, 4.25vw, 62px) !important;
    line-height: 1.10 !important;
    font-weight: 920 !important;
    letter-spacing: 1.0px !important;
    margin-bottom: 0.22rem !important;
    color: rgba(255,255,255,0.98) !important;
    text-shadow: 0 5px 26px rgba(0, 18, 34, 0.48) !important;
}

.home-subtitle-text p {
    max-width: 790px;
    font-size: 18px;
    line-height: 1.85;
    color: rgba(238, 250, 255, 0.96) !important;
    text-shadow: 0 2px 16px rgba(0, 22, 42, 0.48) !important;
}

.home-metric-gap {
    height: 12vh;
}

/* ===== 右侧统一面板：半透明但足够实 ===== */
[data-testid="stMetric"],
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]),
[data-testid="stExpander"],
[data-testid="stCheckbox"],
[data-testid="stToggle"],
[data-testid="stSlider"],
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) {
    background: var(--panel-bg) !important;
    border: 1px solid var(--panel-border) !important;
    border-radius: 22px !important;
    box-shadow: 0 14px 36px rgba(0, 24, 42, 0.12) !important;
    backdrop-filter: blur(8px) saturate(120%) !important;
    -webkit-backdrop-filter: blur(8px) saturate(120%) !important;
}

/* 面板内部深色文字，保证投影仪可读 */
[data-testid="stMetric"] *,
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]) *,
[data-testid="stExpander"] *,
[data-testid="stCheckbox"] *,
[data-testid="stToggle"] *,
[data-testid="stSlider"] *,
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) * {
    color: var(--text-dark) !important;
    text-shadow: none !important;
}

/* ===== 指标卡 ===== */
[data-testid="stMetric"] {
    padding: 16px 18px !important;
}
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: var(--text-soft-dark) !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-dark) !important;
    text-shadow: none !important;
}


/* ===== 图表/表格安全显示：不碰 Plotly 内部图层 ===== */
/* 这里故意不写 [data-testid="stPlotlyChart"] .main-svg 等规则，防止图被 CSS 洗白。 */

/* ===== 输入控件：统一，不再左白右灰 ===== */
[data-testid="stTextInput"],
[data-testid="stNumberInput"],
[data-testid="stDateInput"],
[data-testid="stSelectbox"],
[data-testid="stTextArea"] {
    background: transparent !important;
}

div[data-baseweb="input"],
div[data-baseweb="select"],
div[data-baseweb="base-input"],
div[data-baseweb="textarea"] {
    background: var(--input-bg) !important;
    border: 1px solid var(--input-border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: 0 8px 20px rgba(0, 24, 42, 0.08) !important;
}

/* 内层全部透明，只保留一个统一底色 */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="base-input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="input"] div,
div[data-baseweb="select"] div,
div[data-baseweb="base-input"] div {
    background: transparent !important;
}

input,
textarea,
div[data-baseweb="input"] input,
div[data-baseweb="select"] input,
div[data-baseweb="base-input"] input,
[data-testid="stDateInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: transparent !important;
    color: var(--text-dark) !important;
    border: none !important;
    box-shadow: none !important;
}

/* 数字输入加减按钮：保留浅灰区分，但不再割裂 */
[data-testid="stNumberInput"] button,
[data-testid="stNumberInput"] [role="button"],
div[data-baseweb="input"] button {
    background: var(--input-button-bg) !important;
    color: var(--text-dark) !important;
    border-left: 1px solid rgba(160, 178, 194, 0.70) !important;
    box-shadow: none !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] svg,
div[data-baseweb="select"] [role="button"] {
    color: var(--text-dark) !important;
    fill: var(--text-dark) !important;
}

input::placeholder,
textarea::placeholder {
    color: rgba(85, 104, 120, 0.72) !important;
}

/* ===== tabs ===== */
button[data-baseweb="tab"] {
    background: rgba(225, 234, 241, 0.82) !important;
    color: var(--text-dark) !important;
    border-radius: 14px 14px 0 0 !important;
    font-weight: 850 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(244, 248, 252, 0.96) !important;
    color: #10283A !important;
}

/* ===== 按钮 ===== */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: 14px !important;
    min-height: 45px;
    font-weight: 850 !important;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #28C8FF 0%, #1F8CFF 100%) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.22) !important;
}

div.stButton > button:not([kind="primary"]),
div.stDownloadButton > button {
    background: rgba(38, 133, 214, 0.90) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.28) !important;
}

/* 分割线 */
hr {
    border-color: rgba(255, 255, 255, 0.22) !important;
}

/* =========================================================
   12. 输入控件最终单边框收口版
   目标：
   1）所有输入控件只保留一层主边框；
   2）number_input 的输入区、减号、加号不再各自套边框；
   3）调度计算页的工程参数输入框不再出现断裂、双层描边、拼接感；
   4）不影响图表/表格最终可读性，不影响底部水波。
   ========================================================= */

/* 先清掉 Streamlit 外层容器可能继承到的背景、边框、阴影 */
[data-testid="stTextInput"],
[data-testid="stNumberInput"],
[data-testid="stDateInput"],
[data-testid="stSelectbox"],
[data-testid="stTextArea"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin-bottom: 0.55rem !important;
}

/* 文本、日期、数字输入主体：只保留这一层边框 */
[data-testid="stTextInput"] div[data-baseweb="input"],
[data-testid="stDateInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stTextArea"] div[data-baseweb="textarea"],
[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: rgba(246, 249, 251, 0.92) !important;
    border: 1.2px solid rgba(196, 210, 222, 0.92) !important;
    border-radius: 14px !important;
    box-shadow: 0 6px 16px rgba(0, 24, 42, 0.08) !important;
    overflow: hidden !important;
    min-height: 46px !important;
}

/* 输入主体的所有内层全部透明、无边框，避免多层框 */
[data-testid="stTextInput"] div[data-baseweb="input"] *,
[data-testid="stDateInput"] div[data-baseweb="input"] *,
[data-testid="stNumberInput"] div[data-baseweb="input"] *,
[data-testid="stTextArea"] div[data-baseweb="textarea"] *,
[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* 真正输入文字区域 */
[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #172B3A !important;
    font-size: 15px !important;
    font-weight: 520 !important;
    min-height: 44px !important;
}

/* number_input 的加减按钮：不要单独画外框，只保留内部轻微分隔 */
[data-testid="stNumberInput"] button,
[data-testid="stNumberInput"] [role="button"] {
    background: rgba(232, 238, 244, 0.54) !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    color: #172B3A !important;
    min-width: 42px !important;
    min-height: 44px !important;
}

/* 加减按钮内部图标更清楚 */
[data-testid="stNumberInput"] button *,
[data-testid="stNumberInput"] [role="button"] * {
    color: #172B3A !important;
    fill: #172B3A !important;
    font-weight: 800 !important;
}

/* 只用按钮自身背景做轻微区分，不再画分裂边框 */
[data-testid="stNumberInput"] button:hover,
[data-testid="stNumberInput"] [role="button"]:hover {
    background: rgba(215, 226, 236, 0.72) !important;
}

/* Selectbox 文本和箭头 */
[data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stSelectbox"] div[data-baseweb="select"] svg,
[data-testid="stSelectbox"] div[data-baseweb="select"] [role="button"] {
    color: #172B3A !important;
    fill: #172B3A !important;
}

/* 聚焦状态：只有主边框变蓝，不新增第二层边框 */
[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
[data-testid="stDateInput"] div[data-baseweb="input"]:focus-within,
[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within,
[data-testid="stTextArea"] div[data-baseweb="textarea"]:focus-within,
[data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within {
    border-color: rgba(47, 139, 255, 0.86) !important;
    box-shadow: 0 0 0 2px rgba(47, 139, 255, 0.16),
                0 6px 16px rgba(0, 24, 42, 0.08) !important;
}

/* Placeholder */
[data-testid="stTextInput"] input::placeholder,
[data-testid="stDateInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: rgba(75, 96, 112, 0.68) !important;
}

/* Radio 只保留外层一层框，内部选项不再加框 */
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) {
    background: rgba(236, 242, 247, 0.72) !important;
    border: 1.2px solid rgba(255, 255, 255, 0.62) !important;
    border-radius: 18px !important;
    box-shadow: 0 8px 20px rgba(0, 24, 42, 0.09) !important;
    padding: 12px 16px !important;
}

[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) label,
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) [role="radio"],
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) [role="radiogroup"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Label 在背景图上仍然用白色，保证调度计算页表单标题清楚 */
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label,
[data-testid="stDateInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stTextArea"] label {
    color: rgba(248, 252, 255, 0.96) !important;
    font-weight: 760 !important;
    text-shadow: 0 2px 12px rgba(0, 18, 34, 0.36) !important;
}

/* 取消列内控件因阴影导致的视觉挤压 */
[data-testid="column"] {
    padding-left: 7px !important;
    padding-right: 7px !important;
}


/* =========================================================
   13. 最终展示收口：水波 + 黑字 + 中文表格辅助
   注意：不改 Plotly 内部 main-svg / svg-container，避免图表再次洗白。
   ========================================================= */

/* 让水波重新明显可见：固定在页面底部，盖在背景上方，但不挡点击 */
.subtle-water-line {
    position: fixed !important;
    left: 320px !important;
    right: 0 !important;
    bottom: 0 !important;
    height: 128px !important;
    z-index: 90 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    opacity: 0.62 !important;
    mix-blend-mode: screen !important;
    background:
        linear-gradient(
            0deg,
            rgba(72, 190, 235, 0.22) 0%,
            rgba(168, 235, 255, 0.16) 38%,
            rgba(255, 255, 255, 0.00) 100%
        ) !important;
}

.subtle-water-line::before {
    content: "" !important;
    position: absolute !important;
    left: -12% !important;
    bottom: -66px !important;
    width: 124% !important;
    height: 126px !important;
    border-radius: 50% 50% 0 0 !important;
    background:
        radial-gradient(
            ellipse at 50% 0%,
            rgba(255, 255, 255, 0.74) 0%,
            rgba(170, 238, 255, 0.32) 24%,
            rgba(68, 190, 230, 0.00) 72%
        ) !important;
    filter: blur(0.45px) !important;
    animation: softWaterA 11s ease-in-out infinite !important;
}

.subtle-water-line::after {
    content: "" !important;
    position: absolute !important;
    left: -16% !important;
    bottom: -80px !important;
    width: 132% !important;
    height: 148px !important;
    border-radius: 50% 50% 0 0 !important;
    background:
        radial-gradient(
            ellipse at 50% 0%,
            rgba(230, 252, 255, 0.62) 0%,
            rgba(105, 216, 245, 0.24) 32%,
            rgba(68, 190, 230, 0.00) 76%
        ) !important;
    filter: blur(0.7px) !important;
    animation: softWaterB 15s ease-in-out infinite !important;
}

@keyframes softWaterA {
    0%   { transform: translateY(22px) scaleX(0.96); opacity: 0.26; }
    45%  { transform: translateY(-12px) scaleX(1.05); opacity: 0.58; }
    100% { transform: translateY(22px) scaleX(0.96); opacity: 0.26; }
}

@keyframes softWaterB {
    0%   { transform: translateY(28px) scaleX(1.04); opacity: 0.20; }
    50%  { transform: translateY(-8px) scaleX(0.98); opacity: 0.46; }
    100% { transform: translateY(28px) scaleX(1.04); opacity: 0.20; }
}

/* 浅色卡片内部全部使用黑色/深蓝灰，投影仪上更稳 */
.page-header,
.page-header *,
[data-testid="stMetric"],
[data-testid="stMetric"] *,
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]),
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]) *,
[data-testid="stExpander"],
[data-testid="stExpander"] *,
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]),
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) *,
[data-testid="stCheckbox"],
[data-testid="stCheckbox"] *,
[data-testid="stToggle"],
[data-testid="stToggle"] *,
[data-testid="stSlider"],
[data-testid="stSlider"] * {
    color: #10283A !important;
    fill: #10283A !important;
    text-shadow: none !important;
}

/* tab 文字强制黑色，解决浅色 tab 上白字看不清 */
button[data-baseweb="tab"],
button[data-baseweb="tab"] *,
button[data-baseweb="tab"] p,
button[data-baseweb="tab"] span,
button[data-baseweb="tab"] div {
    color: #10283A !important;
    fill: #10283A !important;
    text-shadow: none !important;
    font-weight: 850 !important;
}

button[data-baseweb="tab"] {
    background: rgba(232, 240, 246, 0.90) !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(247, 250, 253, 0.98) !important;
    border-bottom: 3px solid #FF4B4B !important;
}

/* 指标卡更实一点，字更黑 */
[data-testid="stMetric"] {
    background: rgba(236, 242, 247, 0.82) !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #10283A !important;
    font-weight: 760 !important;
}

[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #22384A !important;
    font-weight: 650 !important;
}

/* 输入框文本继续保持黑色 */
[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] input,
div[data-baseweb="select"] span {
    color: #10283A !important;
}

/* 图表外层不要被水波挡住；水波只在底部视觉出现 */
[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"] {
    position: relative !important;
    z-index: 12 !important;
}


/* =========================================================
   14. app14 前景涌浪版：只在屏幕底部出现，向屏幕涌出
   来源思路：恢复 app14 中 surge-wave-stage/back/mid/front/foam 的四层浪结构。
   这一段只管水波，不碰 Plotly 和 DataFrame，避免图表再次被洗白。
   ========================================================= */

/* 旧的 subtle-water-line 彻底隐藏，避免两套水波互相抵消 */
.subtle-water-line {
    display: none !important;
}

.surge-wave-stage {
    position: fixed !important;
    left: 320px !important;
    right: 0 !important;
    bottom: 0 !important;
    height: 245px !important;
    z-index: 80 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    perspective: 720px !important;
    mix-blend-mode: screen !important;
}

.surge-wave-back,
.surge-wave-mid,
.surge-wave-front,
.surge-foam-front {
    position: absolute !important;
    left: 50% !important;
    bottom: -170px !important;
    transform-origin: center bottom !important;
    pointer-events: none !important;
}

/* 后排浪：较远，先出现，淡 */
.surge-wave-back {
    width: 105vw !important;
    height: 155px !important;
    margin-left: -52.5vw !important;
    border-radius: 54% 54% 0 0 !important;
    background:
        radial-gradient(ellipse at 50% 4%,
            rgba(230, 252, 255, 0.48) 0%,
            rgba(130, 230, 255, 0.24) 18%,
            rgba(82, 205, 255, 0.08) 46%,
            rgba(82, 205, 255, 0.00) 74%),
        linear-gradient(to top, rgba(38, 170, 225, 0.20), rgba(255,255,255,0.00)) !important;
    filter: blur(1.1px) !important;
    animation: surgeBack 6.2s ease-in-out infinite !important;
}

/* 中排浪：更大，更明显，像往前推 */
.surge-wave-mid {
    width: 132vw !important;
    height: 195px !important;
    margin-left: -66vw !important;
    border-radius: 58% 58% 0 0 !important;
    background:
        radial-gradient(ellipse at 50% 2%,
            rgba(255, 255, 255, 0.70) 0%,
            rgba(171, 246, 255, 0.34) 15%,
            rgba(73, 204, 255, 0.14) 43%,
            rgba(73, 204, 255, 0.00) 76%),
        linear-gradient(to top, rgba(31, 151, 210, 0.26), rgba(255,255,255,0.00)) !important;
    filter: blur(0.8px) !important;
    animation: surgeMid 6.2s ease-in-out infinite !important;
}

/* 前排浪：最靠近屏幕，白色泡沫感更强 */
.surge-wave-front {
    width: 165vw !important;
    height: 238px !important;
    margin-left: -82.5vw !important;
    border-radius: 62% 62% 0 0 !important;
    background:
        radial-gradient(ellipse at 50% 1%,
            rgba(255,255,255,0.88) 0%,
            rgba(222, 252, 255, 0.48) 10%,
            rgba(108, 224, 255, 0.18) 38%,
            rgba(108, 224, 255, 0.00) 75%),
        linear-gradient(to top, rgba(29, 151, 215, 0.28), rgba(255,255,255,0.00)) !important;
    filter: blur(0.7px) !important;
    animation: surgeFront 6.2s ease-in-out infinite !important;
}

/* 泡沫线：贴着前排浪尖，最能看出“涌上来—退下去” */
.surge-foam-front {
    width: 170vw !important;
    height: 118px !important;
    margin-left: -85vw !important;
    bottom: -94px !important;
    opacity: 0.0;
    background:
        repeating-radial-gradient(
            ellipse at center,
            rgba(255,255,255,0.72) 0px,
            rgba(255,255,255,0.20) 3px,
            rgba(255,255,255,0.00) 8px,
            rgba(255,255,255,0.00) 18px
        ),
        repeating-linear-gradient(
            4deg,
            rgba(255,255,255,0.00) 0px,
            rgba(255,255,255,0.00) 18px,
            rgba(205,247,255,0.24) 23px,
            rgba(255,255,255,0.00) 34px
        ) !important;
    -webkit-mask-image: linear-gradient(to top, rgba(0,0,0,0.95) 0%, rgba(0,0,0,0.75) 56%, rgba(0,0,0,0.00) 100%) !important;
    mask-image: linear-gradient(to top, rgba(0,0,0,0.95) 0%, rgba(0,0,0,0.75) 56%, rgba(0,0,0,0.00) 100%) !important;
    filter: blur(0.5px) !important;
    animation: foamFront 6.2s ease-in-out infinite !important;
}

/* 向屏幕涌出：小而远 -> 放大并向上 -> 退回 */
@keyframes surgeBack {
    0%   { transform: translateY(55px) scaleX(0.74) scaleY(0.28); opacity: 0.00; }
    15%  { opacity: 0.32; }
    38%  { transform: translateY(-20px) scaleX(1.02) scaleY(0.82); opacity: 0.34; }
    60%  { transform: translateY(8px) scaleX(0.90) scaleY(0.50); opacity: 0.18; }
    100% { transform: translateY(70px) scaleX(0.72) scaleY(0.24); opacity: 0.00; }
}

@keyframes surgeMid {
    0%   { transform: translateY(72px) scaleX(0.72) scaleY(0.24); opacity: 0.00; }
    18%  { opacity: 0.50; }
    42%  { transform: translateY(-34px) scaleX(1.12) scaleY(0.98); opacity: 0.56; }
    62%  { transform: translateY(-4px) scaleX(1.00) scaleY(0.62); opacity: 0.32; }
    100% { transform: translateY(88px) scaleX(0.70) scaleY(0.22); opacity: 0.00; }
}

@keyframes surgeFront {
    0%   { transform: translateY(96px) scaleX(0.72) scaleY(0.20); opacity: 0.00; }
    20%  { opacity: 0.72; }
    46%  { transform: translateY(-52px) scaleX(1.26) scaleY(1.12); opacity: 0.78; }
    66%  { transform: translateY(-8px) scaleX(1.08) scaleY(0.66); opacity: 0.34; }
    100% { transform: translateY(108px) scaleX(0.74) scaleY(0.22); opacity: 0.00; }
}

@keyframes foamFront {
    0%   { transform: translateY(92px) scaleX(0.72) scaleY(0.18); opacity: 0.00; background-position: 0 0, 0 0; }
    22%  { opacity: 0.52; }
    46%  { transform: translateY(-58px) scaleX(1.30) scaleY(1.08); opacity: 0.74; background-position: 45px -26px, 90px -18px; }
    64%  { transform: translateY(-22px) scaleX(1.12) scaleY(0.62); opacity: 0.26; background-position: 90px -44px, 160px -30px; }
    100% { transform: translateY(108px) scaleX(0.76) scaleY(0.20); opacity: 0.00; background-position: 120px -60px, 220px -44px; }
}

/* 重要：图表、表格和三维图不要被水波盖淡 */
[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"] {
    position: relative !important;
    z-index: 20 !important;
}


/* =========================================================
   15. 浅色框黑字最终加强：指标卡、标题卡、提示卡、tab 全部深色
   ========================================================= */
.page-header, .page-header *,
[data-testid="stMetric"], [data-testid="stMetric"] *,
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]),
[data-testid="stAlert"]:not([data-testid="stSidebar"] [data-testid="stAlert"]) *,
button[data-baseweb="tab"], button[data-baseweb="tab"] *,
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]),
[data-testid="stRadio"]:not([data-testid="stSidebar"] [data-testid="stRadio"]) * {
    color: #10283A !important;
    fill: #10283A !important;
    text-shadow: none !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #10283A !important;
    font-weight: 780 !important;
}

button[data-baseweb="tab"] {
    background: rgba(235, 242, 248, 0.92) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(247, 250, 253, 0.98) !important;
    border-bottom: 3px solid #FF4B4B !important;
}


/* =========================================================
   16. 逻辑说明卡片与评审报告卡片
   ========================================================= */
.logic-card,
.formula-card,
.review-report-box {
    background: rgba(245, 250, 255, 0.94);
    color: #0E2A3A !important;
    border: 1px solid rgba(255, 255, 255, 0.78);
    border-radius: 22px;
    padding: 22px 26px;
    margin: 16px 0 20px 0;
    box-shadow: 0 18px 45px rgba(0, 0, 0, 0.16);
    backdrop-filter: blur(12px);
}
.logic-card *,
.formula-card *,
.review-report-box * {
    color: #0E2A3A !important;
    text-shadow: none !important;
}
.logic-card-title,
.formula-title {
    font-size: 1.16rem;
    font-weight: 820;
    letter-spacing: 0.02em;
    margin-bottom: 10px;
}
.logic-card-body,
.formula-desc {
    font-size: 0.98rem;
    line-height: 1.85;
    font-weight: 520;
}
.step-card {
    min-height: 150px;
    background: rgba(247, 250, 253, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.78);
    border-radius: 20px;
    padding: 18px 18px;
    margin: 12px 0;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.13);
}
.step-index {
    display: inline-block;
    background: rgba(31, 143, 220, 0.14);
    border: 1px solid rgba(31, 143, 220, 0.28);
    color: #0E5C8A !important;
    font-weight: 850;
    border-radius: 999px;
    padding: 4px 11px;
    margin-bottom: 10px;
}
.step-title {
    color: #0E2A3A !important;
    font-size: 1.08rem;
    font-weight: 820;
    margin-bottom: 8px;
}
.step-desc {
    color: #24485B !important;
    font-size: 0.92rem;
    line-height: 1.65;
    font-weight: 520;
}
.formula-line {
    display: block;
    background: rgba(255, 255, 255, 0.76);
    border-left: 5px solid rgba(31, 143, 220, 0.78);
    border-radius: 14px;
    padding: 12px 15px;
    margin: 10px 0;
    font-size: 1.15rem;
    font-weight: 760;
    font-family: "Times New Roman", "Microsoft YaHei", serif;
}
.formula-line.small {
    font-size: 1.02rem;
    font-family: "Microsoft YaHei", SimHei, Arial, sans-serif;
}
.formula-title.second {
    margin-top: 18px;
}
.review-report-box {
    max-height: none;
    white-space: normal;
    line-height: 1.9;
    font-size: 1.02rem;
    font-weight: 520;
}
.review-report-box strong,
.review-report-box b {
    font-weight: 820 !important;
}

</style>
""".replace("__APP_BG__", app_bg)

    st.markdown(css, unsafe_allow_html=True)

    st.markdown(
        """
<div class="surge-wave-stage">
    <div class="surge-wave-back"></div>
    <div class="surge-wave-mid"></div>
    <div class="surge-wave-front"></div>
    <div class="surge-foam-front"></div>
</div>
        """,
        unsafe_allow_html=True,
    )





# =========================================================
# 3. 首页全屏 Hero
# =========================================================

def render_fullscreen_home():
    """
    首页主视觉：背景由全局 CSS 负责；本函数只使用原生 Streamlit 组件。
    这样按钮一定能点击，页面不会出现 iframe 空白。
    """
    st.markdown('<div class="home-spacer"></div>', unsafe_allow_html=True)

    st.caption("🌊 RESERVOIR FLOOD CONTROL PLATFORM")

    st.markdown(
        """
        <div class="home-title-text">

        # 真实水库数据驱动的  
        # 防洪调度决策支持平台

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="home-subtitle-text">

        **以真实入库流量为来水边界，自动生成候选防洪调度预案；  
        通过水量平衡演算、风险评价排序与风险规律识别，  
        形成可运行、可解释、可导出的防洪调度决策支持成果。**

        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4, col_blank = st.columns([1.1, 1.1, 1.1, 1.1, 2.9])

    with col1:
        if st.button("进入调度计算", type="primary", use_container_width=True, key="home_to_dispatch"):
            go_to_page("调度计算")
    with col2:
        if st.button("查看风险分析", use_container_width=True, key="home_to_risk"):
            go_to_page("风险分析")
    with col3:
        if st.button("AI风险识别", use_container_width=True, key="home_to_ai"):
            go_to_page("AI风险识别")
    with col4:
        if st.button("三维态势", use_container_width=True, key="home_to_3d"):
            go_to_page("三维态势")

    st.markdown('<div class="home-metric-gap"></div>', unsafe_allow_html=True)

    metric_cols = st.columns(4)
    metric_cols[0].metric("长期真实水库运行数据", "23478 天")
    metric_cols[1].metric("候选调度预案", "96 套")
    metric_cols[2].metric("AI风险规律识别样本", "24192 组")
    metric_cols[3].metric("结果导出与过程留痕", "Excel")




# =========================================================
# 4. 输入控件函数
# =========================================================

def render_inflow_controls():
    st.subheader("一、来水数据设置")

    data_source = st.radio(
        "请选择来水数据来源",
        ["内置典型暴雨情景", "Folsom Lake 真实入库流量"],
        horizontal=True,
        key="data_source",
    )

    if data_source == "内置典型暴雨情景":
        col_rain_1, col_rain_2, col_rain_3, col_rain_4 = st.columns(4)

        with col_rain_1:
            scenario_type = st.selectbox(
                "暴雨情景类型",
                ["常规降雨", "短历时强暴雨", "连续降雨", "极端暴雨"],
                key="scenario_type",
            )

        with col_rain_2:
            peak_flow = st.number_input(
                "洪峰流量 Qmax（m³/s）",
                min_value=100,
                max_value=5000,
                value=900,
                step=100,
                key="peak_flow",
            )

        with col_rain_3:
            peak_time = st.number_input(
                "洪峰出现时间（h）",
                min_value=1,
                max_value=120,
                value=30,
                step=1,
                key="peak_time",
            )

        with col_rain_4:
            duration_hours = st.number_input(
                "模拟总时长（h）",
                min_value=24,
                max_value=168,
                value=72,
                step=6,
                key="duration_hours",
            )

        base_inflow = st.number_input(
            "基础入库流量（m³/s）",
            min_value=0,
            max_value=1000,
            value=60,
            step=10,
            key="base_inflow",
        )

        real_start_date = None
        real_end_date = None

    else:
        st.markdown(
            """
            当前真实数据采用 **Folsom Lake Dam and Powerplant** 的公开水库运行数据，
            包括日均入库流量、日均总出库流量和日水位数据。程序调度演算主要使用其中的入库流量作为真实来水边界。
            """
        )

        col_real_1, col_real_2 = st.columns(2)

        with col_real_1:
            real_start_date = st.date_input(
                "真实数据开始日期",
                value=pd.to_datetime("2023-03-01"),
                min_value=pd.to_datetime("2000-01-01"),
                max_value=pd.to_datetime("2025-12-31"),
                key="real_start_date",
            )

        with col_real_2:
            real_end_date = st.date_input(
                "真实数据结束日期",
                value=pd.to_datetime("2023-03-31"),
                min_value=pd.to_datetime("2000-01-01"),
                max_value=pd.to_datetime("2025-12-31"),
                key="real_end_date",
            )

        scenario_type = "真实入库流量"
        peak_flow = None
        peak_time = None
        duration_hours = None
        base_inflow = None

    return {
        "data_source": data_source,
        "scenario_type": scenario_type,
        "peak_flow": peak_flow,
        "peak_time": peak_time,
        "duration_hours": duration_hours,
        "base_inflow": base_inflow,
        "real_start_date": real_start_date,
        "real_end_date": real_end_date,
    }


def render_reservoir_param_controls():
    st.subheader("二、水库工程参数")

    col1, col2, col3 = st.columns(3)

    with col1:
        reservoir_name = st.text_input("水库名称", value="演示水库", key="reservoir_name")
        dead_level = st.number_input("死水位（m）", value=100.0, key="dead_level")
        dead_storage = st.number_input("死库容（m³）", value=5_000_000, key="dead_storage")

    with col2:
        initial_level = st.number_input("初始水位（m）", value=116.0, key="initial_level")
        flood_limit_level = st.number_input("汛限水位（m）", value=120.0, key="flood_limit_level")
        flood_high_level = st.number_input("防洪高水位（m）", value=125.0, key="flood_high_level")

    with col3:
        storage_per_meter = st.number_input(
            "水位每升高 1m 增加库容（m³/m）",
            value=4_000_000,
            key="storage_per_meter",
        )
        max_release_capacity = st.number_input(
            "最大泄洪能力（m³/s）",
            value=900.0,
            key="max_release_capacity",
        )
        downstream_safe_release = st.number_input(
            "下游安全泄量（m³/s）",
            value=700.0,
            key="downstream_safe_release",
        )

    return {
        "reservoir_name": reservoir_name,
        "dead_level": dead_level,
        "dead_storage": dead_storage,
        "storage_per_meter": storage_per_meter,
        "initial_level": initial_level,
        "flood_limit_level": flood_limit_level,
        "flood_high_level": flood_high_level,
        "max_release_capacity": max_release_capacity,
        "downstream_safe_release": downstream_safe_release,
    }


def build_best_plan_show(best_plan: pd.Series, decision_status: dict | None = None) -> pd.DataFrame:
    decision_status = decision_status or {}
    plan_label = decision_status.get("plan_label", "推荐预案")
    decision_type = decision_status.get("decision_type", "可行推荐")
    decision_note = decision_status.get("decision_note", "")
    feasible_count = decision_status.get("feasible_count", None)
    candidate_count = decision_status.get("candidate_count", None)

    return pd.DataFrame([{
        "方案性质": plan_label,
        "决策类型": decision_type,
        "方案名称": best_plan["plan_name"],
        "候选预案总数": candidate_count,
        "满足硬约束预案数": feasible_count,
        "决策说明": decision_note,
        "是否满足硬约束": best_plan.get("feasible_flag", "未知"),
        "可行性说明": best_plan.get("feasibility_note", ""),
        "预泄开始时间/h": best_plan["pre_release_start_hour"],
        "目标控制水位/m": best_plan["target_control_level"],
        "触发泄洪水位/m": best_plan["trigger_level"],
        "最大允许下泄流量/(m³/s)": best_plan["max_allowed_release"],
        "基础下泄流量/(m³/s)": best_plan["base_release"],
        "最高水位/m": best_plan["max_level"],
        "最大下泄流量/(m³/s)": best_plan["max_release"],
        "超防洪高水位时长/h": best_plan["exceed_flood_high_hours"],
        "超下游安全泄量时长/h": best_plan["exceed_downstream_safe_hours"],
        "洪峰削减率/%": best_plan["peak_reduction_rate"],
        "综合风险分": best_plan["risk_score"],
        "风险等级": best_plan["risk_level"],
    }])


def select_engineering_decision(summary_df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """
    工程决策口径：
    1. 先做硬约束筛选：最高水位≤防洪高水位、最大下泄≤下游安全泄量、最大下泄≤泄洪能力；
    2. 只有在存在满足硬约束的预案时，才称为“推荐预案”；
    3. 如果全部不满足硬约束，不能再推荐，只能给出“相对最小风险方案/失败诊断方案”。
    """
    if summary_df is None or summary_df.empty:
        raise ValueError("summary_df 为空，无法筛选调度方案。")

    candidate_count = int(len(summary_df))

    if "feasible_flag" in summary_df.columns:
        feasible_mask = summary_df["feasible_flag"].astype(str).eq("是")
    else:
        feasible_mask = pd.Series([True] * len(summary_df), index=summary_df.index)

    feasible_df = summary_df.loc[feasible_mask].copy()
    feasible_count = int(len(feasible_df))

    sort_cols = [c for c in [
        "risk_score",
        "water_level_risk",
        "downstream_risk",
        "operation_smoothness_risk",
        "max_level",
        "max_release",
    ] if c in summary_df.columns]

    if feasible_count > 0:
        ranked = feasible_df.sort_values(sort_cols, ascending=True) if sort_cols else feasible_df
        plan = ranked.iloc[0]
        decision_status = {
            "is_feasible_recommendation": True,
            "decision_type": "可行推荐",
            "plan_label": "推荐预案",
            "candidate_count": candidate_count,
            "feasible_count": feasible_count,
            "decision_note": f"已先从 {candidate_count} 套候选方案中筛出 {feasible_count} 套满足硬约束的可行方案，再按综合风险分最低确定推荐预案。",
        }
    else:
        ranked = summary_df.sort_values([c for c in [
            "hard_constraint_penalty",
            "risk_score",
            "flood_high_excess_m",
            "downstream_excess_m3s",
            "max_level",
            "max_release",
        ] if c in summary_df.columns], ascending=True)
        plan = ranked.iloc[0]
        decision_status = {
            "is_feasible_recommendation": False,
            "decision_type": "无可行常规调度方案",
            "plan_label": "相对最小风险方案",
            "candidate_count": candidate_count,
            "feasible_count": 0,
            "decision_note": f"本轮 {candidate_count} 套候选方案中尚未形成同时满足防洪高水位和下游安全泄量等硬约束的常规推荐方案。当前展示候选集中相对风险最低的应急参考方案，并同步提供约束冲突诊断。",
        }

    return plan, decision_status



def _safe_num(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def enhance_summary_risk_scores(
    summary_df: pd.DataFrame,
    all_results: dict,
    reservoir_params: dict,
) -> pd.DataFrame:
    """
    工程约束增强评分：
    原始评分主要看最高水位和最大下泄流量，容易出现若干预案分数接近、图像区分度不足。
    本函数在不改底层水量平衡演算的前提下，重新加入：
    1. 水位过程面积风险；
    2. 防洪高水位硬约束惩罚；
    3. 下游安全泄量硬约束惩罚；
    4. 下泄过程突变风险；
    5. 末水位偏离风险；
    6. 削峰不足惩罚。
    """
    if summary_df is None or summary_df.empty:
        return summary_df

    flood_limit = _safe_num(reservoir_params.get("flood_limit_level"), 120.0)
    flood_high = _safe_num(reservoir_params.get("flood_high_level"), 125.0)
    downstream_safe = max(_safe_num(reservoir_params.get("downstream_safe_release"), 600.0), 1.0)
    max_capacity = max(_safe_num(reservoir_params.get("max_release_capacity"), 900.0), 1.0)
    buffer_m = max(flood_high - flood_limit, 0.1)

    records = []
    for _, row in summary_df.iterrows():
        row_dict = row.to_dict()
        plan_id = int(row_dict.get("plan_id", row_dict.get("预案编号", 0)))
        result_df = all_results.get(plan_id)
        if result_df is None:
            result_df = all_results.get(float(plan_id))
        if result_df is None:
            result_df = all_results.get(str(plan_id))

        if result_df is None or len(result_df) == 0:
            records.append(row_dict)
            continue

        level = result_df["water_level_m"].astype(float)
        release = result_df["release_m3s"].astype(float)
        inflow = result_df["inflow_m3s"].astype(float)

        max_level = float(level.max())
        min_level = float(level.min())
        mean_level = float(level.mean())
        end_level = float(level.iloc[-1])
        max_release = float(release.max())
        max_inflow = float(inflow.max())

        flood_limit_excess_m = max(0.0, max_level - flood_limit)
        flood_high_excess_m = max(0.0, max_level - flood_high)
        downstream_excess_m3s = max(0.0, max_release - downstream_safe)
        capacity_excess_m3s = max(0.0, max_release - max_capacity)

        flood_limit_hours = int((level > flood_limit).sum())
        flood_high_hours = int((level > flood_high).sum())
        downstream_safe_hours = int((release >= downstream_safe * 0.999).sum())
        exceed_downstream_safe_hours = int((release > downstream_safe).sum())

        level_area_above_limit_mh = float(np.maximum(level - flood_limit, 0.0).sum())
        level_area_above_high_mh = float(np.maximum(level - flood_high, 0.0).sum())

        # 过程型水位风险：不仅看最高点，也看高水位持续时间和面积。
        peak_pressure = flood_limit_excess_m / buffer_m
        area_pressure = level_area_above_limit_mh / max(len(level) * buffer_m, 1.0)
        high_area_pressure = level_area_above_high_mh / max(len(level) * buffer_m, 1.0)
        water_level_risk = (
            24.0 * peak_pressure
            + 34.0 * area_pressure
            + 90.0 * high_area_pressure
            + 8.0 * flood_high_hours
        )

        # 下游风险：触及安全泄量上限也算压力；真正超限则强惩罚。
        release_ratio = release / downstream_safe
        downstream_pressure = float(np.mean(np.maximum(release_ratio, 0.0) ** 2))
        downstream_excess_ratio = downstream_excess_m3s / downstream_safe
        downstream_risk = (
            10.0 * downstream_pressure
            + 12.0 * (max_release / downstream_safe)
            + 80.0 * downstream_excess_ratio
            + 5.0 * exceed_downstream_safe_hours
        )

        # 操作平稳性：泄量突变越大，调度执行和下游响应越不平稳。
        if len(release) > 1:
            release_change = np.abs(np.diff(release))
            operation_smoothness_risk = float(
                8.0 * np.mean(release_change) / downstream_safe
                + 4.0 * np.std(release) / downstream_safe
            )
        else:
            operation_smoothness_risk = 0.0

        target_level = _safe_num(row_dict.get("target_control_level"), flood_limit)
        end_level_risk = (
            8.0 * max(0.0, end_level - flood_limit) / buffer_m
            + 2.0 * max(0.0, target_level - end_level) / buffer_m
        )

        if max_inflow > 0:
            peak_reduction_rate = (max_inflow - max_release) / max_inflow * 100.0
        else:
            peak_reduction_rate = _safe_num(row_dict.get("peak_reduction_rate"), 0.0)
        peak_reduction_penalty = max(0.0, 35.0 - peak_reduction_rate) * 0.35

        hard_constraint_penalty = (
            150.0 * flood_high_excess_m
            + 10.0 * flood_high_hours
            + 120.0 * downstream_excess_m3s / downstream_safe
            + 8.0 * exceed_downstream_safe_hours
            + 180.0 * capacity_excess_m3s / max_capacity
        )

        risk_score = (
            water_level_risk
            + downstream_risk
            + operation_smoothness_risk
            + end_level_risk
            + peak_reduction_penalty
            + hard_constraint_penalty
        )

        feasible = (
            flood_high_excess_m <= 1e-6
            and downstream_excess_m3s <= 1e-6
            and capacity_excess_m3s <= 1e-6
        )
        if not feasible:
            risk_level = "高风险"
            feasibility_note = "未满足全部硬约束"
        elif risk_score < 55:
            risk_level = "低风险"
            feasibility_note = "满足硬约束，风险较低"
        elif risk_score < 95:
            risk_level = "中风险"
            feasibility_note = "满足硬约束，但水位或下游压力偏高"
        else:
            risk_level = "高风险"
            feasibility_note = "满足硬约束，但过程压力偏高"

        row_dict.update({
            "max_level": max_level,
            "min_level": min_level,
            "mean_level": mean_level,
            "end_level": end_level,
            "max_release": max_release,
            "max_inflow": max_inflow,
            "flood_limit_excess_m": flood_limit_excess_m,
            "flood_high_excess_m": flood_high_excess_m,
            "downstream_excess_m3s": downstream_excess_m3s,
            "capacity_excess_m3s": capacity_excess_m3s,
            "flood_limit_hours": flood_limit_hours,
            "flood_high_hours": flood_high_hours,
            "downstream_safe_hours": downstream_safe_hours,
            "exceed_flood_high_hours": flood_high_hours,
            "exceed_downstream_safe_hours": exceed_downstream_safe_hours,
            "level_area_above_limit_mh": level_area_above_limit_mh,
            "level_area_above_high_mh": level_area_above_high_mh,
            "peak_reduction_rate": peak_reduction_rate,
            "water_level_risk": water_level_risk,
            "downstream_risk": downstream_risk,
            "operation_smoothness_risk": operation_smoothness_risk,
            "end_level_risk": end_level_risk,
            "peak_reduction_penalty": peak_reduction_penalty,
            "hard_constraint_penalty": hard_constraint_penalty,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "feasible_flag": "是" if feasible else "否",
            "feasibility_note": feasibility_note,
        })
        records.append(row_dict)

    enhanced_df = pd.DataFrame(records)
    sort_cols = [
        "hard_constraint_penalty",
        "risk_score",
        "flood_high_excess_m",
        "downstream_excess_m3s",
        "water_level_risk",
        "downstream_risk",
        "max_level",
        "max_release",
    ]
    sort_cols = [col for col in sort_cols if col in enhanced_df.columns]
    enhanced_df = enhanced_df.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    if "rank" in enhanced_df.columns:
        enhanced_df = enhanced_df.drop(columns=["rank"])
    enhanced_df.insert(0, "rank", range(1, len(enhanced_df) + 1))
    return enhanced_df


def build_risk_component_table(summary_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    component_cols = [
        "plan_name",
        "water_level_risk",
        "downstream_risk",
        "operation_smoothness_risk",
        "end_level_risk",
        "peak_reduction_penalty",
        "hard_constraint_penalty",
        "risk_score",
        "risk_level",
        "feasible_flag",
    ]
    use_cols = [c for c in component_cols if c in summary_df.columns]
    return summary_df.head(top_n)[use_cols].copy()


# =========================================================
# 5. 图表函数
# =========================================================

def plot_flow_process(best_result_df: pd.DataFrame):
    chart_df = best_result_df[["time_hour", "inflow_m3s", "release_m3s"]].copy()

    fig_flow = go.Figure()
    fig_flow.add_trace(go.Scatter(
        x=chart_df["time_hour"],
        y=chart_df["inflow_m3s"],
        mode="lines",
        name="入库流量 Qin",
    ))
    fig_flow.add_trace(go.Scatter(
        x=chart_df["time_hour"],
        y=chart_df["release_m3s"],
        mode="lines",
        name="下泄流量 Qout",
    ))
    fig_flow.update_layout(
        xaxis_title="时间 / h",
        yaxis_title="流量 / (m³/s)",
        hovermode="x unified",
        height=430,
        legend_title="流量类型",
    )
    st.plotly_chart(apply_glass_plotly_style(fig_flow), use_container_width=True)


def plot_level_process(best_result_df: pd.DataFrame, reservoir_params: dict):
    chart_df = best_result_df[["time_hour", "water_level_m"]].copy()
    flood_limit_level = reservoir_params["flood_limit_level"]
    flood_high_level = reservoir_params["flood_high_level"]

    fig_level = go.Figure()
    fig_level.add_trace(go.Scatter(
        x=chart_df["time_hour"],
        y=chart_df["water_level_m"],
        mode="lines",
        name="模拟水位",
    ))
    fig_level.add_trace(go.Scatter(
        x=chart_df["time_hour"],
        y=[flood_limit_level] * len(chart_df),
        mode="lines",
        name="汛限水位",
        line=dict(dash="dash"),
    ))
    fig_level.add_trace(go.Scatter(
        x=chart_df["time_hour"],
        y=[flood_high_level] * len(chart_df),
        mode="lines",
        name="防洪高水位",
        line=dict(dash="dash"),
    ))
    fig_level.update_layout(
        xaxis_title="时间 / h",
        yaxis_title="水位 / m",
        hovermode="x unified",
        height=430,
        legend_title="水位类型",
    )
    st.plotly_chart(apply_glass_plotly_style(fig_level), use_container_width=True)


def plot_top10_risk(summary_df: pd.DataFrame):
    """展示前 10 个候选预案的风险构成，而不是只画几个相差很小的总分柱。"""
    component_df = build_risk_component_table(summary_df, top_n=10)
    if component_df.empty:
        st.info("暂无风险构成数据。")
        return

    component_labels = {
        "water_level_risk": "水位风险",
        "downstream_risk": "下游风险",
        "operation_smoothness_risk": "操作平稳性",
        "end_level_risk": "末水位偏离",
        "peak_reduction_penalty": "削峰不足",
        "hard_constraint_penalty": "硬约束惩罚",
    }
    available_components = [c for c in component_labels if c in component_df.columns]

    fig = go.Figure()
    for col in available_components:
        fig.add_trace(go.Bar(
            x=component_df["plan_name"],
            y=component_df[col],
            name=component_labels[col],
            hovertemplate="预案=%{x}<br>" + component_labels[col] + "=%{y:.2f}<extra></extra>",
        ))

    if "risk_score" in component_df.columns:
        fig.add_trace(go.Scatter(
            x=component_df["plan_name"],
            y=component_df["risk_score"],
            mode="lines+markers+text",
            name="综合风险分",
            text=[f"{v:.1f}" for v in component_df["risk_score"]],
            textposition="top center",
            line=dict(width=3),
            yaxis="y2",
        ))

    fig.update_layout(
        title="前 10 个候选预案的风险构成与综合风险分",
        xaxis_title="候选预案",
        yaxis_title="分项风险贡献",
        yaxis2=dict(
            title="综合风险分",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        barmode="stack",
        height=500,
        legend_title="风险来源",
    )
    st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)

    with st.expander("查看风险构成明细表"):
        st.dataframe(localize_display_dataframe(component_df), use_container_width=True)


def plot_risk_bubble(summary_df: pd.DataFrame):
    """用水位风险—下游风险散点替代原先几乎水平一条线的气泡图。"""
    required_cols = {"water_level_risk", "downstream_risk", "risk_score", "risk_level", "plan_name"}
    if not required_cols.issubset(summary_df.columns):
        st.info("当前风险排序表缺少分项风险字段，已跳过风险散点图。")
        return

    scatter_df = summary_df.copy()
    scatter_df["显示大小"] = scatter_df["risk_score"].clip(lower=8, upper=max(scatter_df["risk_score"].quantile(0.90), 10))
    fig = px.scatter(
        scatter_df,
        x="water_level_risk",
        y="downstream_risk",
        size="显示大小",
        color="risk_level",
        hover_name="plan_name",
        hover_data={
            "risk_score": ":.2f",
            "max_level": ":.2f",
            "max_release": ":.2f",
            "flood_high_excess_m": ":.2f" if "flood_high_excess_m" in scatter_df.columns else False,
            "downstream_excess_m3s": ":.2f" if "downstream_excess_m3s" in scatter_df.columns else False,
            "显示大小": False,
        },
        labels={
            "water_level_risk": "水位风险分",
            "downstream_risk": "下游风险分",
            "risk_level": "风险等级",
        },
        height=500,
    )
    fig.update_layout(
        title="候选预案的水位风险—下游风险分布",
        xaxis_title="水位风险分",
        yaxis_title="下游风险分",
        legend_title="风险等级",
    )
    st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)


def plot_risk_heatmap(summary_df: pd.DataFrame):
    """用预泄时机 × 目标控制水位展示策略组合的平均风险。"""
    required_cols = {"pre_release_start_hour", "target_control_level", "risk_score"}
    if not required_cols.issubset(summary_df.columns):
        st.info("当前风险排序表缺少热力图所需字段，已跳过风险热力图。")
        return

    heat_df = summary_df.pivot_table(
        index="pre_release_start_hour",
        columns="target_control_level",
        values="risk_score",
        aggfunc="mean",
    ).sort_index()

    fig = go.Figure(data=go.Heatmap(
        z=heat_df.values,
        x=[f"{float(x):.1f}" for x in heat_df.columns],
        y=[f"{float(y):.0f}" for y in heat_df.index],
        colorscale="YlOrRd",
        colorbar=dict(title="平均风险分"),
        hovertemplate="目标控制水位=%{x} m<br>预泄开始时间=%{y} h<br>平均风险分=%{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="预泄开始时间与目标控制水位组合下的平均风险分",
        xaxis_title="目标控制水位 / m",
        yaxis_title="预泄开始时间 / h",
        height=460,
    )
    st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)


def plot_feasibility_margin(summary_df: pd.DataFrame):
    """展示硬约束安全余量：防洪高水位余量和下游安全泄量余量。"""
    needed = {"plan_name", "max_level", "max_release", "risk_score"}
    if not needed.issubset(summary_df.columns):
        st.info("当前结果缺少硬约束余量图所需字段。")
        return

    params = st.session_state.get("reservoir_params", {})
    flood_high = _safe_num(params.get("flood_high_level"), 125.0)
    downstream_safe = _safe_num(params.get("downstream_safe_release"), 600.0)

    margin_df = summary_df.head(20).copy()
    margin_df["防洪高水位余量/m"] = flood_high - margin_df["max_level"]
    margin_df["下游安全泄量余量/(m³/s)"] = downstream_safe - margin_df["max_release"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=margin_df["plan_name"],
        y=margin_df["防洪高水位余量/m"],
        name="防洪高水位余量/m",
    ))
    fig.add_trace(go.Bar(
        x=margin_df["plan_name"],
        y=margin_df["下游安全泄量余量/(m³/s)"],
        name="下游安全泄量余量/(m³/s)",
        yaxis="y2",
    ))
    fig.add_hline(y=0, line_dash="dash", annotation_text="水位硬约束边界")
    fig.update_layout(
        title="候选预案硬约束安全余量（前20）",
        xaxis_title="候选预案",
        yaxis_title="防洪高水位余量 / m",
        yaxis2=dict(
            title="下游安全泄量余量 / (m³/s)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        height=480,
        barmode="group",
        legend_title="安全余量",
    )
    st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)


def plot_basic_3d_status(best_result_df: pd.DataFrame, reservoir_params: dict, best_plan: pd.Series):
    max_level = float(best_plan["max_level"])
    flood_limit_level = float(reservoir_params["flood_limit_level"])
    flood_high_level = float(reservoir_params["flood_high_level"])

    # 为了可视化效果，使用相对高程而不是绝对水位。
    z_water = max_level - reservoir_params["dead_level"]
    z_limit = flood_limit_level - reservoir_params["dead_level"]
    z_high = flood_high_level - reservoir_params["dead_level"]

    x = np.linspace(-6, 6, 40)
    y = np.linspace(-4, 4, 30)
    X, Y = np.meshgrid(x, y)
    Z = np.full_like(X, z_water)

    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=X,
        y=Y,
        z=Z,
        opacity=0.72,
        showscale=False,
        name="最高水位水面",
    ))

    # 简化坝体墙面
    fig.add_trace(go.Mesh3d(
        x=[5.8, 6.2, 6.2, 5.8, 5.8, 6.2, 6.2, 5.8],
        y=[-4, -4, 4, 4, -4, -4, 4, 4],
        z=[0, 0, 0, 0, z_high + 2, z_high + 2, z_high + 2, z_high + 2],
        i=[0, 0, 0, 4, 4, 5, 1, 2, 3, 7, 6, 6],
        j=[1, 2, 3, 5, 6, 6, 5, 6, 7, 4, 5, 7],
        k=[2, 3, 0, 6, 7, 1, 0, 1, 2, 3, 4, 3],
        opacity=0.82,
        name="坝体",
    ))

    # 安全水位线
    for z, name in [(z_limit, "汛限水位"), (z_high, "防洪高水位")]:
        fig.add_trace(go.Scatter3d(
            x=[-6, 6, 6, -6, -6],
            y=[-4, -4, 4, 4, -4],
            z=[z, z, z, z, z],
            mode="lines",
            name=name,
            line=dict(width=6),
        ))

    fig.update_layout(
        height=620,
        scene=dict(
            xaxis_title="库区横向",
            yaxis_title="库区纵向",
            zaxis_title="相对水位 / m",
            camera=dict(eye=dict(x=1.55, y=-1.7, z=1.05)),
        ),
        title="三维水库调度态势示意图",
        margin=dict(l=0, r=0, b=0, t=42),
    )

    st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)


# =========================================================
# 6. 各分页
# =========================================================

def show_home_page():
    render_fullscreen_home()

    render_info_card(
        "系统主线",
        "真实来水接入 → 候选预案生成 → 逐时水量平衡演算 → 硬约束筛选 → 综合风险排序 → "
        "风险主控因素识别 → 工程评审 → 成果导出。推荐预案由工程演算和风险评价得到，机器学习模块用于提炼风险规律与主控因素。",
        "🧭",
    )

    cols = st.columns(7)
    steps = ["真实来水", "预案生成", "水量平衡", "风险排序", "AI识别", "工程评审", "成果导出"]
    for col, step in zip(cols, steps):
        col.button(step, use_container_width=True, disabled=True, key=f"flow_{step}")


def show_data_page():
    render_page_header(
        "来水数据",
        "展示长期真实水库运行数据与所选真实来水窗口，体现系统对真实水文过程的接入与展示能力。",
    )

    real_data_path = "data/folsom_2000_2025_inflow_release_elevation_clean.csv"

    try:
        real_df = load_folsom_real_data(real_data_path)
    except Exception as exc:
        st.error(f"真实数据读取失败：{exc}")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("数据记录数", f"{len(real_df)} 行")
    col2.metric("起始日期", str(real_df["date"].min().date()))
    col3.metric("结束日期", str(real_df["date"].max().date()))
    col4.metric("最大入库流量", f"{real_df['inflow_m3s'].max():.2f} m³/s")

    st.divider()

    col_date1, col_date2 = st.columns(2)
    with col_date1:
        start_date = st.date_input(
            "展示窗口开始日期",
            value=pd.to_datetime("2023-03-01"),
            min_value=real_df["date"].min(),
            max_value=real_df["date"].max(),
            key="data_page_start",
        )
    with col_date2:
        end_date = st.date_input(
            "展示窗口结束日期",
            value=pd.to_datetime("2023-03-31"),
            min_value=real_df["date"].min(),
            max_value=real_df["date"].max(),
            key="data_page_end",
        )

    try:
        _, window_df = extract_real_inflow_window(
            real_df=real_df,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        st.error(f"窗口截取失败：{exc}")
        return

    show_df = window_df.copy().set_index("date")

    st.markdown("#### 真实入库流量与真实总出库流量")
    fig_flow = go.Figure()
    fig_flow.add_trace(go.Scatter(
        x=show_df.index,
        y=show_df["inflow_m3s"],
        mode="lines",
        name="真实入库流量",
    ))
    fig_flow.add_trace(go.Scatter(
        x=show_df.index,
        y=show_df["release_m3s"],
        mode="lines",
        name="真实总出库流量",
    ))
    fig_flow.update_layout(
        xaxis_title="日期",
        yaxis_title="流量 / (m³/s)",
        hovermode="x unified",
        height=430,
    )
    st.plotly_chart(apply_glass_plotly_style(fig_flow), use_container_width=True)

    st.markdown("#### 真实水库水位变化")
    fig_level = go.Figure()
    fig_level.add_trace(go.Scatter(
        x=show_df.index,
        y=show_df["elevation_m"],
        mode="lines",
        name="真实水位",
    ))
    fig_level.update_layout(
        xaxis_title="日期",
        yaxis_title="水位 / m",
        hovermode="x unified",
        height=430,
    )
    st.plotly_chart(apply_glass_plotly_style(fig_level), use_container_width=True)

    st.markdown("#### 所选真实数据窗口表")
    st.dataframe(localize_display_dataframe(window_df), use_container_width=True)


def show_dispatch_page():
    render_page_header(
        "调度计算",
        "设置来水边界和水库工程参数，自动生成候选防洪调度预案，并基于水量平衡演算和安全约束筛选调度方案。",
    )

    inflow_settings = render_inflow_controls()
    reservoir_params = render_reservoir_param_controls()

    st.divider()
    st.subheader("三、自动生成预案并批量演算")
    st.markdown(
        """
        系统将基于预泄开始时间、目标控制水位、触发泄洪水位、最大允许下泄流量和基础下泄流量，
        自动组合生成候选防洪调度预案，并对每套预案进行逐时水量平衡演算。
        """
    )
    render_decision_logic_explainer(reservoir_params)

    run_button = st.button(
        "🚀 生成预案并运行批量调度演算",
        type="primary",
        use_container_width=True,
    )

    if not run_button:
        st.info("设置参数后点击上方按钮运行。运行结果会自动保存，并可在“风险分析”“三维态势”“成果导出”等页面继续查看。")
        return

    with st.spinner("正在生成候选预案并进行批量水量平衡演算..."):
        data_source = inflow_settings["data_source"]

        if data_source == "内置典型暴雨情景":
            inflow_df = generate_inflow_scenario(
                scenario_type=inflow_settings["scenario_type"],
                duration_hours=int(inflow_settings["duration_hours"]),
                peak_flow=float(inflow_settings["peak_flow"]),
                peak_time=int(inflow_settings["peak_time"]),
                base_flow=float(inflow_settings["base_inflow"]),
            )
            inflow_source_note = f"内置典型暴雨情景：{inflow_settings['scenario_type']}"
            real_window_df = None

        else:
            real_data_path = "data/folsom_2000_2025_inflow_release_elevation_clean.csv"
            real_df = load_folsom_real_data(real_data_path)

            inflow_df, real_window_df = extract_real_inflow_window(
                real_df=real_df,
                start_date=inflow_settings["real_start_date"],
                end_date=inflow_settings["real_end_date"],
            )

            inflow_source_note = (
                f"Folsom Lake 真实入库流量："
                f"{inflow_settings['real_start_date']} 至 {inflow_settings['real_end_date']}"
            )

        plans_df = generate_dispatch_plans(reservoir_params)

        summary_df, all_results = batch_evaluate_plans(
            inflow_df=inflow_df,
            plans_df=plans_df,
            reservoir_params=reservoir_params,
        )

        # 用工程约束增强评分重新排序，避免仅凭少数指标造成预案区分度不足。
        summary_df = enhance_summary_risk_scores(
            summary_df=summary_df,
            all_results=all_results,
            reservoir_params=reservoir_params,
        )

        best_plan, decision_status = select_engineering_decision(summary_df)
        best_plan_id = int(best_plan["plan_id"])
        best_result_df = all_results[best_plan_id]
        best_plan_show = build_best_plan_show(best_plan, decision_status)

        save_dispatch_to_state(
            inflow_df=inflow_df,
            real_window_df=real_window_df,
            inflow_source_note=inflow_source_note,
            plans_df=plans_df,
            summary_df=summary_df,
            all_results=all_results,
            best_plan=best_plan,
            best_result_df=best_result_df,
            best_plan_show=best_plan_show,
            reservoir_params=reservoir_params,
            decision_status=decision_status,
        )

    st.success("批量调度演算完成！")
    st.info(f"当前来水数据来源：{inflow_source_note}")

    st.subheader("四、总体计算结果")
    plan_label = decision_status.get("plan_label", "推荐预案")
    if not decision_status.get("is_feasible_recommendation", True):
        st.error("本轮候选方案尚未形成满足全部硬约束的常规推荐结果，页面展示相对风险较低的参考方案并同步给出约束诊断。")
        st.markdown(f"**决策说明：** {decision_status.get('decision_note', '')}")
    else:
        st.success(decision_status.get("decision_note", "已从可行方案中筛选出推荐预案。"))
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("候选预案数量", f"{len(plans_df)} 套")
    col_b.metric(plan_label, str(best_plan["plan_name"]))
    col_c.metric("综合风险分", f"{best_plan['risk_score']:.2f}")
    col_d.metric("风险等级", str(best_plan["risk_level"]))

    col_e, col_f, col_g, col_h = st.columns(4)
    col_e.metric("最高水位", f"{best_plan['max_level']:.2f} m")
    col_f.metric("防洪高水位", f"{reservoir_params['flood_high_level']:.2f} m")
    col_g.metric("最大下泄流量", f"{best_plan['max_release']:.2f} m³/s")
    col_h.metric("下游安全泄量", f"{reservoir_params['downstream_safe_release']:.2f} m³/s")

    if best_plan["max_level"] > reservoir_params["flood_high_level"]:
        st.error("水库风险提示：当前方案最高水位突破防洪高水位控制线，需进一步优化预泄和下泄控制参数。")
    else:
        st.success("水库风险提示：当前方案最高水位控制在防洪高水位以下。")

    if best_plan["max_release"] > reservoir_params["downstream_safe_release"]:
        st.warning("下游风险提示：当前方案最大下泄流量突破下游安全泄量，需进一步优化下泄约束或配套预警措施。")
    else:
        st.success("下游风险提示：当前方案最大下泄流量控制在下游安全泄量以内；当流量贴近上限时，应关注下游承压时长。")

    render_best_plan_reason(best_plan, decision_status, reservoir_params)

    st.markdown(f"#### {plan_label}参数")
    st.dataframe(localize_display_dataframe(best_plan_show), use_container_width=True)

    st.markdown(f"#### {plan_label}过程曲线")
    tab1, tab2 = st.tabs(["流量过程", "水位过程"])
    with tab1:
        plot_flow_process(best_result_df)
    with tab2:
        plot_level_process(best_result_df, reservoir_params)


def show_risk_page():
    render_page_header(
        "风险分析",
        "解释为什么选择当前方案：先检查硬约束是否满足，再展示水位、流量、方案排序和多维风险分布。",
    )

    if not has_dispatch_result():
        render_empty_result_notice("调度计算")
        return

    summary_df = st.session_state["summary_df"]
    best_plan = st.session_state["best_plan"]
    best_result_df = st.session_state["best_result_df"]
    reservoir_params = st.session_state["reservoir_params"]

    st.success(f"已读取最近一次调度演算结果：{st.session_state.get('inflow_source_note', '未知来水来源')}")

    decision_status = st.session_state.get("decision_status", {})
    plan_label = decision_status.get("plan_label", "推荐预案")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(plan_label, str(best_plan["plan_name"]))
    col2.metric("综合风险分", f"{best_plan['risk_score']:.2f}")
    col3.metric("最高水位", f"{best_plan['max_level']:.2f} m")
    col4.metric("最大下泄", f"{best_plan['max_release']:.2f} m³/s")

    if not decision_status.get("is_feasible_recommendation", True):
        st.error("本轮没有满足全部硬约束的可行预案。当前页面展示的是相对最小风险方案，用于诊断失败原因，不可在汇报中称为推荐方案。")
        st.markdown(f"**决策说明：** {decision_status.get('decision_note', '')}")
    elif str(best_plan.get("feasible_flag", "是")) != "是":
        st.warning("当前方案仍未满足全部硬约束，不代表工程上可直接采用。")
    else:
        st.success("当前推荐预案满足防洪高水位、下游安全泄量和泄洪能力硬约束。")

    with st.expander("查看评分标准：综合风险分为什么能排序", expanded=False):
        render_balance_and_scoring_explainer()

    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "水位过程",
        "流量过程",
        "风险构成",
        "风险散点",
        "策略热力图",
        "约束余量",
    ])

    with tab1:
        plot_level_process(best_result_df, reservoir_params)
    with tab2:
        plot_flow_process(best_result_df)
    with tab3:
        plot_top10_risk(summary_df)
    with tab4:
        plot_risk_bubble(summary_df)
    with tab5:
        plot_risk_heatmap(summary_df)
    with tab6:
        plot_feasibility_margin(summary_df)

    st.markdown("#### 候选预案风险排序表")
    st.dataframe(localize_display_dataframe(summary_df), use_container_width=True)

    st.markdown("#### 推荐预案逐时演算结果")
    st.dataframe(localize_display_dataframe(best_result_df), use_container_width=True)


def show_ai_page():
    render_page_header(
        "AI风险识别",
        "基于大量调度演算样本，利用随机森林总结风险等级形成规律和主控因素。",
    )

    reservoir_params = st.session_state.get("reservoir_params")
    if reservoir_params is None:
        # 没跑过调度时，也给一套默认参数，保证 AI 页可独立演示
        reservoir_params = {
            "reservoir_name": "演示水库",
            "dead_level": 100.0,
            "dead_storage": 5_000_000,
            "storage_per_meter": 4_000_000,
            "initial_level": 116.0,
            "flood_limit_level": 120.0,
            "flood_high_level": 125.0,
            "max_release_capacity": 900.0,
            "downstream_safe_release": 700.0,
        }

    render_ml_explainer()

    run_ml_button = st.button(
        "🤖 运行风险规律识别模型",
        type="primary",
        use_container_width=True,
    )

    if run_ml_button:
        with st.spinner("正在基于 1955—2026 年长期真实数据构造样本并训练随机森林模型，请稍等..."):
            ml_real_data_path = "data/folsom_1955_2026_inflow_release_elevation_clean.csv"
            ml_real_df = load_folsom_real_data(ml_real_data_path)

            samples_df, selected_windows = build_ml_training_samples(
                real_df=ml_real_df,
                base_reservoir_params=reservoir_params,
            )

            model, ml_metrics = train_random_forest_risk_model(samples_df)

            feature_explanation_df = generate_feature_explanation(
                ml_metrics["feature_importance_df"]
            )

            st.session_state["ml_real_df_len"] = len(ml_real_df)
            st.session_state["selected_windows"] = selected_windows
            st.session_state["ml_metrics"] = ml_metrics
            st.session_state["feature_explanation_df"] = feature_explanation_df

    if "ml_metrics" not in st.session_state:
        st.info("点击上方按钮即可生成风险等级样本、训练随机森林模型并展示主控因素。")
        return

    ml_metrics = st.session_state["ml_metrics"]
    selected_windows = st.session_state["selected_windows"]
    feature_explanation_df = st.session_state["feature_explanation_df"]

    st.success("风险规律识别模型训练完成！")

    col_ml_1, col_ml_2, col_ml_3, col_ml_4 = st.columns(4)
    col_ml_1.metric("真实数据记录数", f"{st.session_state['ml_real_df_len']} 行")
    col_ml_2.metric("代表性来水窗口", f"{len(selected_windows)} 个")
    col_ml_3.metric("训练样本总数", f"{ml_metrics['total_samples']} 组")
    col_ml_4.metric("风险等级复现率", f"{ml_metrics['accuracy']:.4f}")

    st.markdown("#### 1. 自动选取的代表性真实来水窗口")
    st.dataframe(localize_display_dataframe(selected_windows), use_container_width=True)

    st.markdown("#### 2. 风险等级样本数量")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.dataframe(localize_display_dataframe(ml_metrics["label_counts"]), use_container_width=True)
    with col_b:
        fig_label = px.bar(
            ml_metrics["label_counts"],
            x="risk_level",
            y="count",
            text="count",
            labels={"risk_level": "风险等级", "count": "样本数量"},
        )
        fig_label.update_traces(textposition="outside")
        fig_label.update_layout(height=380, showlegend=False)
        st.plotly_chart(apply_glass_plotly_style(fig_label), use_container_width=True)

    st.markdown("#### 3. 随机森林混淆矩阵")
    st.dataframe(localize_display_dataframe(ml_metrics["confusion_df"]), use_container_width=True)

    st.markdown("#### 4. 风险主控因素重要性排序")
    feature_top10_df = ml_metrics["feature_importance_df"].head(10).copy()
    feature_top10_df["影响因素"] = feature_top10_df["feature"].map(cn_feature_name)

    fig_feature = px.bar(
        feature_top10_df,
        x="importance",
        y="影响因素",
        orientation="h",
        text="importance",
        labels={"importance": "特征重要性", "影响因素": "影响因素"},
    )
    fig_feature.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_feature.update_layout(
        yaxis=dict(autorange="reversed"),
        height=520,
        showlegend=False,
    )
    st.plotly_chart(apply_glass_plotly_style(fig_feature), use_container_width=True)

    st.markdown("#### 5. 风险主控因素工程解释")
    st.dataframe(localize_display_dataframe(localize_feature_dataframe(feature_explanation_df.head(10))), use_container_width=True)

    st.info(
        """
        结果解释：这里的“风险等级复现率”表示随机森林对工程演算后风险等级标签的一致识别程度。
        调度计算页面负责生成推荐方案；本页用于展示来水条件、库水位状态和调度参数对风险等级的影响。
        """
    )


def show_3d_page():
    render_page_header(
        "三维态势",
        "用轻量三维工程沙盘展示坝体、水面、泄洪闸、汛限水位和防洪高水位，增强调度结果的空间表达。",
    )

    if not has_dispatch_result():
        render_empty_result_notice("调度计算")
        return

    best_result_df = st.session_state["best_result_df"]
    reservoir_params = st.session_state["reservoir_params"]
    best_plan = st.session_state["best_plan"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("最高水位", f"{best_plan['max_level']:.2f} m")
    col2.metric("汛限水位", f"{reservoir_params['flood_limit_level']:.2f} m")
    col3.metric("防洪高水位", f"{reservoir_params['flood_high_level']:.2f} m")
    col4.metric("最大下泄", f"{best_plan['max_release']:.2f} m³/s")

    tab1, tab2, tab3 = st.tabs(["三维工程态势", "水位过程动画", "建模说明"])

    with tab1:
        if create_enhanced_reservoir_3d is not None:
            fig = create_enhanced_reservoir_3d(
                best_result_df=best_result_df,
                reservoir_params=reservoir_params,
                best_plan=best_plan,
            )
            st.plotly_chart(apply_glass_plotly_style(fig), use_container_width=True)
        else:
            st.warning("未检测到 visualization_3d.py，已使用基础 3D 示意图。")
            plot_basic_3d_status(best_result_df, reservoir_params, best_plan)

    with tab2:
        if create_level_animation_3d is not None:
            fig_anim = create_level_animation_3d(
                best_result_df=best_result_df,
                reservoir_params=reservoir_params,
            )
            st.plotly_chart(apply_glass_plotly_style(fig_anim), use_container_width=True)
            st.caption("提示：动画最多抽取 24 个时刻，避免浏览器卡顿。")
        else:
            st.info("未检测到 visualization_3d.py，暂不显示三维动画。")

    with tab3:
        st.markdown(
            """
            ### 三维态势图说明

            该模块采用工程沙盘式表达，重点展示调度计算结果中的关键空间关系：

            - 库区水面与坝体的相对位置；
            - 推荐预案下的最高水位；
            - 汛限水位与防洪高水位两条安全控制线；
            - 泄洪闸门与下泄方向；
            - 水位过程随时间变化的动态趋势。

            通过三维表达，可以更直观地展示“水位—坝体—泄洪—安全控制线”之间的关系。
            """
        )




def normalize_review_context(context: dict, best_plan: pd.Series | dict, reservoir_params: dict | None = None) -> dict:
    """
    工程评审页上下文规范化：
    review_engine 返回的是中文嵌套结构，例如：
        context["推荐预案参数与结果"]["预案名称"]
    但页面指标卡使用的是英文扁平键，例如：
        context["plan_name"]
    为避免 KeyError，这里统一补齐扁平字段。
    """
    context = dict(context or {})
    plan = dict(best_plan) if not isinstance(best_plan, dict) else dict(best_plan)
    params = reservoir_params or {}

    result = context.get("推荐预案参数与结果", {})
    if not isinstance(result, dict):
        result = {}

    context.setdefault("plan_name", result.get("预案名称", plan.get("plan_name", "未知预案")))
    context.setdefault("risk_level", result.get("风险等级", plan.get("risk_level", "未知")))
    context.setdefault("max_level", result.get("最高水位_m", plan.get("max_level", 0.0)))
    context.setdefault("max_release", result.get("最大下泄_m3s", plan.get("max_release", 0.0)))
    context.setdefault("risk_score", result.get("综合风险分", plan.get("risk_score", 0.0)))
    context.setdefault("feasible_flag", result.get("可行性", plan.get("feasible_flag", "未知")))

    decision_status = context.get("工程决策口径", {})
    if not isinstance(decision_status, dict):
        decision_status = {}
    context["工程决策口径"] = decision_status

    # 兼容工程参数的扁平字段，便于后续显示或导出
    project_params = context.get("水库工程参数", {})
    if not isinstance(project_params, dict):
        project_params = {}
    context.setdefault("flood_limit_level", project_params.get("汛限水位_m", params.get("flood_limit_level", 120.0)))
    context.setdefault("flood_high_level", project_params.get("防洪高水位_m", params.get("flood_high_level", 125.0)))
    context.setdefault("downstream_safe_release", project_params.get("下游安全泄量_m3s", params.get("downstream_safe_release", 600.0)))

    return context


def show_review_page():
    render_page_header(
        "工程评审",
        "基于调度演算结果自动生成工程化评审意见。可使用本地规则评审，也可在配置 API Key 后接入在线大语言模型。",
    )

    if not has_dispatch_result():
        render_empty_result_notice("调度计算")
        return

    if build_dispatch_context is None or generate_review is None:
        st.error("未检测到 review_engine.py。请确认该文件已经放在 app.py 同级目录。")
        return

    best_plan = st.session_state["best_plan"]
    best_result_df = st.session_state["best_result_df"]
    summary_df = st.session_state["summary_df"]
    reservoir_params = st.session_state["reservoir_params"]
    inflow_source_note = st.session_state.get("inflow_source_note", "")

    context = build_dispatch_context(
        best_plan=best_plan,
        reservoir_params=reservoir_params,
        best_result_df=best_result_df,
        summary_df=summary_df,
        inflow_source_note=inflow_source_note,
    )
    decision_status = st.session_state.get("decision_status", {})
    context["工程决策口径"] = decision_status
    context = normalize_review_context(context, best_plan, reservoir_params)

    plan_label = decision_status.get("plan_label", "推荐预案")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(plan_label, context.get("plan_name", "未知预案"))
    col2.metric("风险等级", context.get("risk_level", "未知"))
    col3.metric("最高水位", f'{float(context.get("max_level", 0.0)):.2f} m')
    col4.metric("最大下泄", f'{float(context.get("max_release", 0.0)):.2f} m³/s')

    st.markdown("#### 评审方式")
    use_online_llm = st.toggle(
        "启用在线大语言模型评审（可选，推荐 DeepSeek）",
        value=False,
        help="未配置 API Key 时会自动回退到本地规则评审。",
    )

    api_key = ""
    provider = "deepseek"
    model_name = "deepseek-v4-pro"

    if use_online_llm:
        provider_label = st.selectbox(
            "模型供应商",
            ["DeepSeek", "OpenAI"],
            index=0,
            help="DeepSeek 使用 OpenAI-compatible API，适合本项目低成本接入。",
        )
        provider = "deepseek" if provider_label == "DeepSeek" else "openai"

        col_key, col_model = st.columns([2, 1])
        with col_key:
            key_label = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
            api_key = st.text_input(
                key_label,
                value="",
                type="password",
                help=f"也可以不填，程序会尝试读取环境变量或 Streamlit secrets 中的 {key_label}。",
            )
        with col_model:
            default_model = "deepseek-v4-pro" if provider == "deepseek" else "gpt-4.1-mini"
            model_name = st.text_input("模型名称", value=default_model)

        # 尝试读取 st.secrets
        if not api_key:
            try:
                secret_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
                api_key = st.secrets.get(secret_name, "")
            except Exception:
                api_key = ""

    user_question = st.text_area(
        "补充评审要求",
        value="请按课程设计说明书口径进行工程评审，控制在600字以内。请使用稳健、工程化措辞，重点说明：方案是否满足硬约束、最高水位与防洪高水位关系、最大下泄与下游安全泄量关系、主要风险来源和后续复算建议。",
        height=100,
    )

    if st.button("生成工程评审意见", type="primary", use_container_width=True):
        with st.spinner("正在生成工程评审意见..."):
            try:
                review_text = generate_review(
                    context,
                    user_question=user_question,
                    use_online_llm=use_online_llm,
                    api_key=api_key,
                    model=model_name,
                    provider=provider,
                )
            except TypeError:
                review_text = (
                    "### 当前 review_engine.py 版本较旧，已自动使用本地规则评审\n\n"
                    "> 如果需要启用 DeepSeek，请同时覆盖我提供的 review_engine.py。\n\n"
                    + generate_review(
                        context,
                        user_question=user_question,
                        use_online_llm=False,
                        api_key=None,
                        model=model_name,
                    )
                )
            except Exception as exc:
                review_text = (
                    "### 在线大模型评审暂未成功，已自动切换为本地规则评审\n\n"
                    f"> 回退原因：{exc}\n\n"
                    + generate_review(
                        context,
                        user_question=user_question,
                        use_online_llm=False,
                        api_key=None,
                        model=model_name,
                    )
                )
            st.session_state["engineering_review_text"] = review_text

    if "engineering_review_text" in st.session_state:
        render_review_report_box(st.session_state["engineering_review_text"])

        st.download_button(
            label="下载评审意见 Markdown",
            data=st.session_state["engineering_review_text"].encode("utf-8"),
            file_name="防洪调度工程评审意见.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with st.expander("查看传入评审引擎的结构化上下文"):
        st.json(context)


def show_export_page():
    render_page_header(
        "成果导出",
        "导出候选预案、风险排序、推荐预案过程和真实数据窗口，保证结果可复核、可提交、可留痕。",
    )

    if not has_dispatch_result():
        render_empty_result_notice("调度计算")
        return

    plans_df = st.session_state["plans_df"]
    summary_df = st.session_state["summary_df"]
    best_result_df = st.session_state["best_result_df"]
    best_plan_show = st.session_state["best_plan_show"]
    inflow_df = st.session_state["inflow_df"]
    real_window_df = st.session_state["real_window_df"]

    st.markdown("#### 决策方案摘要")
    st.dataframe(localize_display_dataframe(best_plan_show), use_container_width=True)

    export_file_path = "outputs/dispatch_results.xlsx"

    excel_path = export_dispatch_results(
        output_path=export_file_path,
        plans_df=plans_df,
        summary_df=summary_df,
        best_result_df=best_result_df,
        best_plan_show=best_plan_show,
        inflow_df=inflow_df,
        real_window_df=real_window_df,
    )

    with open(excel_path, "rb") as file:
        st.download_button(
            label="📥 下载 Excel 计算结果",
            data=file,
            file_name="水库防洪调度计算结果.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )

    st.success(f"Excel 结果文件已生成：{excel_path}")

    st.markdown("#### 导出文件内容")
    st.markdown(
        """
        - 候选调度预案表  
        - 预案综合风险排序表  
        - 推荐预案逐时水量平衡演算结果  
        - 推荐预案核心指标摘要  
        - 真实数据窗口或入库流量边界  
        """
    )


def show_about_page():
    render_page_header(
        "系统说明",
        "集中说明系统的计算逻辑、评分标准、风险识别方法和展示路径，保证结果可解释、可复核、可答辩。",
    )

    render_info_card(
        "系统定位",
        "本系统面向水库防洪调度课程实践，以真实/典型来水过程为输入，围绕预泄时机、水位控制和下泄流量控制"
        "自动构建候选方案库，并通过逐时水量平衡演算、硬约束筛选与综合风险排序形成推荐结果。",
        "🎯",
    )

    st.markdown("### 一、推荐方案是怎么产生的")
    render_decision_logic_explainer(st.session_state.get("reservoir_params"))

    st.markdown("### 二、综合风险分如何理解")
    render_balance_and_scoring_explainer()

    st.markdown("### 三、模块分工与展示重点")
    boundary_df = pd.DataFrame([
        {"模块": "水量平衡演算", "定位": "核心计算", "作用": "逐时计算库容、水位和下泄过程，是推荐排序的基础。"},
        {"模块": "硬约束筛选", "定位": "安全底线", "作用": "先排除突破防洪高水位、下游安全泄量或最大泄洪能力的方案。"},
        {"模块": "综合风险评分", "定位": "多指标比选", "作用": "在可行方案中比较水位风险、下游风险、平稳性、末水位和削峰效果。"},
        {"模块": "随机森林", "定位": "风险识别", "作用": "从大量演算样本中识别风险等级形成规律和主控因素，为风险解释提供支撑。"},
        {"模块": "大语言模型评审", "定位": "评审生成", "作用": "把结构化计算结果整理成工程评审意见，提升说明书表达完整性。"},
        {"模块": "三维态势", "定位": "工程沙盘", "作用": "展示坝体、水面、泄洪方向和安全水位线，增强空间表达效果。"},
    ])
    st.dataframe(boundary_df, use_container_width=True, hide_index=True)

    st.markdown("### 四、推荐展示路径")
    render_logic_step_cards([
        ("1", "首页总览", "展示平台定位、数据规模和计算主流程。"),
        ("2", "来水数据", "展示真实数据接入能力和所选来水窗口。"),
        ("3", "调度计算", "运行 96 套方案演算，并解释预案生成和评分标准。"),
        ("4", "风险分析", "查看水位过程、流量过程、风险构成和约束余量。"),
        ("5", "AI识别", "展示风险等级形成规律和主控风险因素。"),
    ])
    render_logic_step_cards([
        ("6", "三维态势", "用工程沙盘辅助理解水位线和泄洪方向。"),
        ("7", "工程评审", "生成简洁评审意见，说明方案特征和后续复算建议。"),
        ("8", "成果导出", "下载 Excel，保留候选方案、排序和逐时演算过程。"),
    ])

    render_info_card(
        "汇报主线建议",
        "展示时可按“真实来水接入—96套候选预案—逐时水量平衡—硬约束筛选—综合风险排序—风险识别—工程评审—成果导出”的主线展开。",
        "🧭",
    )


# =========================================================
# 7. 侧边栏分页入口
# =========================================================

PAGES = [
    "首页总览",
    "来水数据",
    "调度计算",
    "风险分析",
    "AI风险识别",
    "三维态势",
    "工程评审",
    "成果导出",
    "系统说明",
]

inject_global_css()

query_page = get_query_page("首页总览")

pending_page = st.session_state.pop("_pending_page", None)
if pending_page in PAGES:
    st.session_state["page_selector"] = pending_page
elif "page_selector" not in st.session_state or st.session_state["page_selector"] not in PAGES:
    st.session_state["page_selector"] = query_page

st.sidebar.markdown("## 🌊 防洪调度平台")
st.sidebar.caption("真实来水 · 预案生成 · 水量平衡 · 风险排序 · AI识别 · 成果导出")

page = st.sidebar.radio(
    "功能导航",
    PAGES,
    key="page_selector",
)

st.sidebar.divider()
if has_dispatch_result():
    st.sidebar.success("已有调度演算结果，可进入风险分析、三维态势和成果导出页面。")
else:
    st.sidebar.info("尚未运行调度演算。请先进入“调度计算”。")

if page == "首页总览":
    show_home_page()
elif page == "来水数据":
    show_data_page()
elif page == "调度计算":
    show_dispatch_page()
elif page == "风险分析":
    show_risk_page()
elif page == "AI风险识别":
    show_ai_page()
elif page == "三维态势":
    show_3d_page()
elif page == "工程评审":
    show_review_page()
elif page == "成果导出":
    show_export_page()
elif page == "系统说明":
    show_about_page()
