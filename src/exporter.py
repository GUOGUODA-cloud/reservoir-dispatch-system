import pandas as pd
from pathlib import Path


def export_dispatch_results(
    output_path,
    plans_df,
    summary_df,
    best_result_df,
    best_plan_show,
    inflow_df=None,
    real_window_df=None
):
    """
    导出水库防洪调度计算结果到 Excel。

    包含：
    1. 候选预案表
    2. 风险排序表
    3. 推荐预案参数
    4. 推荐预案逐时过程
    5. 入库流量过程
    6. 真实水库数据窗口（如果有）
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        plans_df.to_excel(writer, sheet_name="候选调度预案", index=False)
        summary_df.to_excel(writer, sheet_name="风险排序结果", index=False)
        best_plan_show.to_excel(writer, sheet_name="推荐预案参数", index=False)
        best_result_df.to_excel(writer, sheet_name="推荐预案逐时过程", index=False)

        if inflow_df is not None:
            inflow_df.to_excel(writer, sheet_name="入库流量过程", index=False)

        if real_window_df is not None:
            real_window_df.to_excel(writer, sheet_name="真实水库数据窗口", index=False)

    return str(output_path)