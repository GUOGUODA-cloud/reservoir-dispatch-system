import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from src.data_loader import extract_real_inflow_window
from src.plans import generate_dispatch_plans
from src.evaluation import batch_evaluate_plans


# 随机森林输入特征
# 注意：这些特征不是凭空来的，而是由真实来水窗口、工程参数和调度预案参数组成
FEATURE_COLUMNS = [
    "window_max_inflow",
    "window_mean_inflow",
    "window_total_inflow",
    "initial_level",
    "flood_limit_level",
    "flood_high_level",
    "max_release_capacity",
    "downstream_safe_release",
    "pre_release_start_hour",
    "target_control_level",
    "trigger_level",
    "max_allowed_release",
    "base_release"
]


def select_representative_windows(real_df, window_days=31, high_n=6, medium_n=4, normal_n=4):
    """
    从长期真实水库数据中自动选择若干代表性来水窗口。

    选择三类窗口：
    1. 高流量窗口：代表洪水压力大的过程；
    2. 中等流量窗口：代表一般调度压力过程；
    3. 低流量窗口：代表常规低风险过程。

    这样可以避免机器学习样本只集中在极端洪水或低风险情景。
    """

    df = real_df.sort_values("date").reset_index(drop=True).copy()

    candidates = []

    # 按月滑动，避免窗口过密导致重复太强
    step_days = 31

    for start_idx in range(0, len(df) - window_days + 1, step_days):
        window_df = df.iloc[start_idx:start_idx + window_days].copy()

        start_date = window_df["date"].iloc[0]
        end_date = window_df["date"].iloc[-1]

        max_inflow = window_df["inflow_m3s"].max()
        mean_inflow = window_df["inflow_m3s"].mean()
        total_inflow = window_df["inflow_m3s"].sum()

        candidates.append({
            "start_date": start_date,
            "end_date": end_date,
            "window_max_inflow": max_inflow,
            "window_mean_inflow": mean_inflow,
            "window_total_inflow": total_inflow
        })

    candidates_df = pd.DataFrame(candidates)

    if candidates_df.empty:
        raise ValueError("真实数据长度不足，无法提取代表性来水窗口。")

    # 1. 高流量窗口：最大入库流量最高
    high_windows = candidates_df.sort_values(
        by="window_max_inflow",
        ascending=False
    ).head(high_n)

    # 2. 低流量窗口：最大入库流量最低
    normal_windows = candidates_df.sort_values(
        by="window_max_inflow",
        ascending=True
    ).head(normal_n)

    # 3. 中等流量窗口：靠近中位数的窗口
    median_inflow = candidates_df["window_max_inflow"].median()

    candidates_df["distance_to_median"] = (
        candidates_df["window_max_inflow"] - median_inflow
    ).abs()

    medium_windows = candidates_df.sort_values(
        by="distance_to_median",
        ascending=True
    ).head(medium_n)

    selected_windows = pd.concat(
        [high_windows, medium_windows, normal_windows],
        ignore_index=True
    ).drop_duplicates(subset=["start_date", "end_date"])

    selected_windows = selected_windows.reset_index(drop=True)
    selected_windows["window_id"] = selected_windows.index + 1

    # 删除辅助列，保持输出表简洁
    if "distance_to_median" in selected_windows.columns:
        selected_windows = selected_windows.drop(columns=["distance_to_median"])

    return selected_windows


def build_ml_training_samples(real_df, base_reservoir_params):
    """
    构造机器学习训练样本。

    样本来源：
    真实入库流量窗口 × 不同工程运行条件 × 96套调度预案

    每一行样本表示：
    在某个真实来水窗口、某组工程参数和某套调度预案下，
    通过水量平衡演算得到的风险等级。

    注意：
    机器学习不替代水量平衡计算，也不直接决定最优预案。
    它只是从大量演算结果中学习风险等级形成规律。
    """

    selected_windows = select_representative_windows(real_df)

    flood_limit_level = base_reservoir_params["flood_limit_level"]
    flood_high_level = base_reservoir_params["flood_high_level"]

    # 不同初始水位，用来模拟暴雨来临前水库蓄水状态不同
    initial_level_values = [
        flood_limit_level - 2.0,
        flood_limit_level,
        flood_high_level - 0.5
    ]

    # 不同最大泄洪能力，用来模拟泄洪建筑物能力差异
    base_max_release_capacity = base_reservoir_params["max_release_capacity"]

    max_release_capacity_values = [
        base_max_release_capacity * 0.8,
        base_max_release_capacity,
        base_max_release_capacity * 1.2
    ]

    # 不同下游安全泄量，用来模拟下游防洪承载能力差异
    base_downstream_safe_release = base_reservoir_params["downstream_safe_release"]

    downstream_safe_release_values = [
        base_downstream_safe_release * 0.8,
        base_downstream_safe_release
    ]

    training_records = []

    for _, window_row in selected_windows.iterrows():
        start_date = window_row["start_date"]
        end_date = window_row["end_date"]

        inflow_df, _ = extract_real_inflow_window(
            real_df=real_df,
            start_date=start_date,
            end_date=end_date
        )

        window_max_inflow = inflow_df["inflow_m3s"].max()
        window_mean_inflow = inflow_df["inflow_m3s"].mean()
        window_total_inflow = inflow_df["inflow_m3s"].sum()

        for initial_level in initial_level_values:
            for max_release_capacity in max_release_capacity_values:
                for downstream_safe_release in downstream_safe_release_values:

                    reservoir_params = base_reservoir_params.copy()
                    reservoir_params["initial_level"] = initial_level
                    reservoir_params["max_release_capacity"] = max_release_capacity
                    reservoir_params["downstream_safe_release"] = downstream_safe_release

                    plans_df = generate_dispatch_plans(reservoir_params)

                    summary_df, _ = batch_evaluate_plans(
                        inflow_df=inflow_df,
                        plans_df=plans_df,
                        reservoir_params=reservoir_params
                    )

                    for _, row in summary_df.iterrows():
                        training_records.append({
                            "window_id": window_row["window_id"],
                            "window_start_date": start_date,
                            "window_end_date": end_date,

                            # 真实来水窗口特征
                            "window_max_inflow": window_max_inflow,
                            "window_mean_inflow": window_mean_inflow,
                            "window_total_inflow": window_total_inflow,

                            # 工程参数特征
                            "initial_level": initial_level,
                            "flood_limit_level": reservoir_params["flood_limit_level"],
                            "flood_high_level": reservoir_params["flood_high_level"],
                            "max_release_capacity": max_release_capacity,
                            "downstream_safe_release": downstream_safe_release,

                            # 调度预案参数特征
                            "plan_id": row["plan_id"],
                            "plan_name": row["plan_name"],
                            "pre_release_start_hour": row["pre_release_start_hour"],
                            "target_control_level": row["target_control_level"],
                            "trigger_level": row["trigger_level"],
                            "max_allowed_release": row["max_allowed_release"],
                            "base_release": row["base_release"],

                            # 工程演算结果
                            "max_level": row["max_level"],
                            "max_release": row["max_release"],
                            "exceed_flood_high_hours": row["exceed_flood_high_hours"],
                            "exceed_downstream_safe_hours": row["exceed_downstream_safe_hours"],
                            "peak_reduction_rate": row["peak_reduction_rate"],
                            "risk_score": row["risk_score"],
                            "risk_level": row["risk_level"]
                        })

    samples_df = pd.DataFrame(training_records)

    return samples_df, selected_windows


def train_random_forest_risk_model(samples_df):
    """
    训练随机森林风险识别模型。

    模型任务：
    根据真实来水特征、工程参数和预案参数，
    判断该方案属于低风险、中风险还是高风险。

    注意：
    该模型用于“风险规律识别与影响因素分析”，
    不用于替代水量平衡演算，也不直接替代风险排序。
    """

    X = samples_df[FEATURE_COLUMNS].copy()
    y = samples_df["risk_level"].copy()

    label_counts = y.value_counts().reset_index()
    label_counts.columns = ["risk_level", "count"]

    if y.nunique() < 2:
        raise ValueError("风险等级只有一种，无法训练分类模型。请增加更多来水窗口或参数组合。")

    # 如果每一类样本数量都足够，则使用分层划分
    min_class_count = y.value_counts().min()

    if min_class_count >= 2:
        stratify_value = y
    else:
        stratify_value = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify_value
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    labels = sorted(y.unique())

    confusion = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    confusion_df = pd.DataFrame(
        confusion,
        index=[f"真实_{label}" for label in labels],
        columns=[f"预测_{label}" for label in labels]
    )

    feature_importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    }).sort_values(
        by="importance",
        ascending=False
    ).reset_index(drop=True)

    metrics = {
        "accuracy": accuracy,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "total_samples": len(samples_df),
        "label_counts": label_counts,
        "confusion_df": confusion_df,
        "feature_importance_df": feature_importance_df
    }

    return model, metrics


def generate_feature_explanation(feature_importance_df):
    """
    根据特征重要性生成工程解释文字。

    这个函数用于把机器学习结果转化为水利工程语言，
    避免页面只显示一堆机器学习指标。
    """

    explanation_map = {
        "window_max_inflow": "真实来水窗口的洪峰流量越大，短时入库压力越强，水库越容易进入高风险状态。",
        "window_mean_inflow": "平均入库流量反映持续来水压力，持续高流量会增加库水位抬升风险。",
        "window_total_inflow": "总来水量越大，水库需要调蓄的水量越多，防洪库容压力越大。",
        "initial_level": "暴雨前初始水位越高，可用防洪库容越小，是影响风险等级的重要因素。",
        "flood_limit_level": "汛限水位决定汛期允许控制水位，是防洪调度的重要基准。",
        "flood_high_level": "防洪高水位是水库安全控制线，接近或超过该水位会显著增加风险。",
        "max_release_capacity": "最大泄洪能力反映泄洪建筑物的工程能力，能力越强，水库腾库调节空间越大。",
        "downstream_safe_release": "下游安全泄量反映下游河道承载能力，约束越严格，水库调度空间越小。",
        "pre_release_start_hour": "预泄开始时间影响暴雨前腾库效果，提前预泄通常有助于降低最高水位。",
        "target_control_level": "目标控制水位越低，预留防洪库容越多，但也可能增加提前泄水需求。",
        "trigger_level": "触发泄洪水位决定何时启动或增强泄洪，影响水位上涨阶段的控制效果。",
        "max_allowed_release": "最大允许下泄流量影响水库水位控制和下游安全之间的平衡。",
        "base_release": "基础下泄流量影响平时腾库速度和暴雨前库容准备状态。"
    }

    explanation_records = []

    for _, row in feature_importance_df.iterrows():
        feature = row["feature"]
        importance = row["importance"]

        explanation_records.append({
            "feature": feature,
            "importance": importance,
            "engineering_explanation": explanation_map.get(
                feature,
                "该因素会影响调度演算结果和风险等级。"
            )
        })

    return pd.DataFrame(explanation_records)