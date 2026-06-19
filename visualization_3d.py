from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _level_to_scene_z(level: float, dead_level: float, scale: float = 0.42) -> float:
    """
    把真实水位转换成三维示意图中的相对高度。
    使用适度压缩比例，避免 Plotly 里水位线被拉得过高、显得像透明盒子。
    """
    return max(0.35, (float(level) - float(dead_level)) * scale + 0.55)


def _add_box(
    fig: go.Figure,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    color: str,
    opacity: float,
    name: str,
    showlegend: bool = False,
    hovertemplate: str | None = None,
):
    """添加长方体。"""
    x = [x0, x1, x1, x0, x0, x1, x1, x0]
    y = [y0, y0, y1, y1, y0, y0, y1, y1]
    z = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [0, 0, 0, 4, 4, 5, 1, 2, 3, 7, 6, 6]
    j = [1, 2, 3, 5, 6, 6, 5, 6, 7, 4, 5, 7]
    k = [2, 3, 0, 6, 7, 1, 0, 1, 2, 3, 4, 3]

    fig.add_trace(
        go.Mesh3d(
            x=x, y=y, z=z, i=i, j=j, k=k,
            color=color,
            opacity=opacity,
            name=name,
            showlegend=showlegend,
            hovertemplate=hovertemplate or f"{name}<extra></extra>",
            flatshading=True,
        )
    )


def _add_gravity_dam(
    fig: go.Figure,
    *,
    z_top: float,
    y0: float = -5.8,
    y1: float = 5.8,
):
    """
    添加一个简化重力坝/闸坝体。
    x 为上下游方向，y 为坝轴方向，z 为相对高程。
    """
    # 梯形坝体：上游面较直，下游面斜坡
    vertices = np.array([
        [-0.45, y0, 0.0],
        [ 1.90, y0, 0.0],
        [ 1.90, y1, 0.0],
        [-0.45, y1, 0.0],
        [-0.18, y0, z_top],
        [ 0.62, y0, z_top],
        [ 0.62, y1, z_top],
        [-0.18, y1, z_top],
    ])

    faces_i = [0, 0, 0, 4, 4, 5, 1, 2, 3, 7, 6, 6]
    faces_j = [1, 2, 3, 5, 6, 6, 5, 6, 7, 4, 5, 7]
    faces_k = [2, 3, 0, 6, 7, 1, 0, 1, 2, 3, 4, 3]

    fig.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces_i,
            j=faces_j,
            k=faces_k,
            color="rgb(184, 192, 194)",
            opacity=0.96,
            flatshading=True,
            name="混凝土重力坝",
            hovertemplate="混凝土重力坝<extra></extra>",
        )
    )

    # 坝顶道路
    _add_box(
        fig,
        x0=-0.35, x1=0.95,
        y0=y0 - 0.22, y1=y1 + 0.22,
        z0=z_top, z1=z_top + 0.16,
        color="rgb(211, 218, 220)",
        opacity=1.0,
        name="坝顶道路",
    )

    # 闸墩
    for yy in np.linspace(y0 + 1.2, y1 - 1.2, 6):
        _add_box(
            fig,
            x0=-0.42, x1=0.72,
            y0=yy - 0.08, y1=yy + 0.08,
            z0=0.4, z1=z_top + 0.25,
            color="rgb(158, 167, 171)",
            opacity=0.94,
            name="闸墩",
        )

    # 闸门
    gate_centers = np.linspace(y0 + 1.9, y1 - 1.9, 5)
    for idx, yy in enumerate(gate_centers, start=1):
        _add_box(
            fig,
            x0=-0.52, x1=-0.43,
            y0=yy - 0.42, y1=yy + 0.42,
            z0=0.85, z1=z_top - 0.75,
            color="rgb(20, 91, 125)",
            opacity=0.92,
            name=f"泄洪闸门{idx}",
            hovertemplate=f"泄洪闸门{idx}<extra></extra>",
        )

    # 坝顶启闭机房
    for yy in [y0 + 1.5, 0.0, y1 - 1.5]:
        _add_box(
            fig,
            x0=-0.32, x1=0.45,
            y0=yy - 0.34, y1=yy + 0.34,
            z0=z_top + 0.16, z1=z_top + 0.82,
            color="rgb(221, 232, 235)",
            opacity=1.0,
            name="启闭机房",
        )


def create_enhanced_reservoir_3d(
    best_result_df: pd.DataFrame,
    reservoir_params: Dict[str, Any],
    best_plan: pd.Series | Dict[str, Any],
) -> go.Figure:
    """
    更真实一些的三维水库工程沙盘。

    注意：
    - 这是课程展示用工程沙盘，不是实测地形数字孪生。
    - 重点表达库区、坝体、闸门、下泄、汛限水位、防洪高水位的空间关系。
    """
    dead_level = _safe_float(reservoir_params.get("dead_level", 100.0), 100.0)
    flood_limit = _safe_float(reservoir_params.get("flood_limit_level", 120.0), 120.0)
    flood_high = _safe_float(reservoir_params.get("flood_high_level", 125.0), 125.0)
    max_level = _safe_float(best_plan.get("max_level", flood_limit), flood_limit)
    max_release = _safe_float(best_plan.get("max_release", 0.0), 0.0)
    risk_level = str(best_plan.get("risk_level", "未知"))
    risk_score = _safe_float(best_plan.get("risk_score", 0.0), 0.0)

    z_water = _level_to_scene_z(max_level, dead_level)
    z_limit = _level_to_scene_z(flood_limit, dead_level)
    z_high = _level_to_scene_z(flood_high, dead_level)
    z_top = max(z_high + 1.2, z_water + 1.8, 9.0)

    fig = go.Figure()

    # =====================================================
    # 1. 地形：库区峡谷 + 下游河道
    # =====================================================
    x = np.linspace(-10.5, 7.5, 110)
    y = np.linspace(-6.5, 6.5, 86)
    X, Y = np.meshgrid(x, y)

    # 峡谷地形：y 越靠岸越高，坝前略深，下游河槽较低
    valley = (
        0.22
        + 0.070 * np.abs(Y) ** 1.72
        + 0.016 * (X + 4.5) ** 2
        - 0.85 * np.exp(-((X + 1.2) ** 2) / 11.0) * np.exp(-(Y ** 2) / 10.0)
        - 0.50 * np.exp(-((X - 2.5) ** 2) / 9.0) * np.exp(-(Y ** 2) / 2.3)
    )
    valley += 0.10 * np.sin(X * 0.9) * np.cos(Y * 0.8)
    valley = np.clip(valley, 0.0, z_top - 0.3)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=valley,
            colorscale=[
                [0.00, "rgb(49, 68, 58)"],
                [0.33, "rgb(79, 95, 74)"],
                [0.68, "rgb(111, 121, 91)"],
                [1.00, "rgb(151, 151, 118)"],
            ],
            opacity=1.0,
            showscale=False,
            name="峡谷地形",
            hoverinfo="skip",
            lighting=dict(ambient=0.55, diffuse=0.72, roughness=0.62, specular=0.18),
        )
    )

    # 下游河道水面
    xd = np.linspace(1.15, 7.4, 44)
    yd = np.linspace(-1.45, 1.45, 20)
    XD, YD = np.meshgrid(xd, yd)
    ZD = np.full_like(XD, 0.58) + 0.04 * np.sin(XD * 1.4)

    fig.add_trace(
        go.Surface(
            x=XD,
            y=YD,
            z=ZD,
            colorscale=[
                [0.00, "rgb(11, 92, 126)"],
                [1.00, "rgb(64, 168, 195)"],
            ],
            opacity=0.84,
            showscale=False,
            name="下游河道",
            hoverinfo="skip",
        )
    )

    # =====================================================
    # 2. 水库水面：只在坝前上游出现
    # =====================================================
    xr = np.linspace(-9.8, -0.28, 80)
    yr = np.linspace(-4.85, 4.85, 58)
    XR, YR = np.meshgrid(xr, yr)

    # 边缘自然收窄，避免一整块矩形水面
    edge_mask = np.abs(YR) < (5.05 - 0.12 * np.maximum(0, XR + 9.8))
    ZR = np.full_like(XR, z_water)
    ZR += 0.035 * np.sin(XR * 1.7 + YR * 0.9) + 0.025 * np.cos(YR * 1.8)
    ZR = np.where(edge_mask, ZR, np.nan)

    fig.add_trace(
        go.Surface(
            x=XR,
            y=YR,
            z=ZR,
            colorscale=[
                [0.00, "rgb(6, 82, 118)"],
                [0.50, "rgb(22, 143, 174)"],
                [1.00, "rgb(92, 205, 222)"],
            ],
            opacity=0.76,
            showscale=False,
            name="库区最高水面",
            hovertemplate=f"最高水位 {max_level:.2f} m<extra></extra>",
            lighting=dict(ambient=0.65, diffuse=0.55, roughness=0.25, specular=0.42),
        )
    )

    # =====================================================
    # 3. 坝体与闸门
    # =====================================================
    _add_gravity_dam(fig, z_top=z_top)

    # 泄流箭头：用 cones，比之前几条线更像工程流向
    gate_y = np.linspace(-3.6, 3.6, 5)
    fig.add_trace(
        go.Cone(
            x=np.full_like(gate_y, 1.05),
            y=gate_y,
            z=np.full_like(gate_y, max(0.9, z_water - 1.5)),
            u=np.full_like(gate_y, 1.75),
            v=np.zeros_like(gate_y),
            w=np.full_like(gate_y, -0.20),
            sizemode="absolute",
            sizeref=0.55,
            anchor="tail",
            colorscale=[
                [0, "rgb(69, 223, 145)"],
                [1, "rgb(151, 255, 197)"],
            ],
            showscale=False,
            name="下泄方向",
            hovertemplate=f"下泄方向<br>最大下泄 {max_release:.0f} m³/s<extra></extra>",
        )
    )

    # =====================================================
    # 4. 控制水位线：放在库区范围，不再做透明大盒子
    # =====================================================
    def add_level_line(z, name, color, width=7):
        xs = [-9.5, -0.35, -0.35, -9.5, -9.5]
        ys = [-4.7, -4.7, 4.7, 4.7, -4.7]
        fig.add_trace(
            go.Scatter3d(
                x=xs, y=ys, z=[z] * 5,
                mode="lines",
                line=dict(color=color, width=width),
                name=name,
                hovertemplate=f"{name}<extra></extra>",
            )
        )

    add_level_line(z_limit, f"汛限水位 {flood_limit:.2f} m", "rgb(255, 204, 84)", 6)
    add_level_line(z_high, f"防洪高水位 {flood_high:.2f} m", "rgb(255, 92, 92)", 7)

    # =====================================================
    # 5. 3D 标注
    # =====================================================
    fig.add_trace(
        go.Scatter3d(
            x=[-7.9, -2.4, 0.95, 4.6],
            y=[4.95, -5.25, 5.35, 1.8],
            z=[z_water + 0.55, z_limit + 0.35, z_high + 0.55, 1.4],
            mode="text",
            text=[
                f"最高水位 {max_level:.2f} m",
                f"汛限 {flood_limit:.2f} m",
                f"防洪高 {flood_high:.2f} m",
                f"下泄 {max_release:.0f} m³/s",
            ],
            textfont=dict(size=12, color="rgb(36, 56, 72)"),
            name="工程标注",
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # 2D 信息卡，避免在 3D 里堆太多字
    fig.add_annotation(
        x=0.015,
        y=0.965,
        xref="paper",
        yref="paper",
        align="left",
        showarrow=False,
        text=(
            f"<b>推荐预案：</b>{best_plan.get('plan_name', '未知')}<br>"
            f"<b>风险等级：</b>{risk_level}　<b>风险分：</b>{risk_score:.2f}<br>"
            f"<b>最高水位：</b>{max_level:.2f} m　<b>最大下泄：</b>{max_release:.0f} m³/s"
        ),
        font=dict(size=13, color="rgb(36, 56, 72)"),
        bgcolor="rgba(255, 255, 255, 0.34)",
        bordercolor="rgba(91, 210, 255, 0.28)",
        borderwidth=1,
        borderpad=8,
    )

    fig.update_layout(
        title="三维水库防洪调度工程沙盘",
        height=690,
        margin=dict(l=0, r=0, b=0, t=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgb(36, 56, 72)"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.02,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(255,255,255,0.28)",
            bordercolor="rgba(91, 210, 255, 0.18)",
            borderwidth=1,
        ),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                title="上下游方向",
                showbackground=False,
                gridcolor="rgba(52, 84, 110, 0.18)",
                zeroline=False,
                color="rgba(36,56,72,0.86)",
            ),
            yaxis=dict(
                title="坝轴方向",
                showbackground=False,
                gridcolor="rgba(52, 84, 110, 0.18)",
                zeroline=False,
                color="rgba(36,56,72,0.86)",
            ),
            zaxis=dict(
                title="相对高程",
                showbackground=False,
                gridcolor="rgba(52, 84, 110, 0.18)",
                zeroline=False,
                color="rgba(36,56,72,0.86)",
                range=[0, z_top + 1.25],
            ),
            camera=dict(eye=dict(x=1.35, y=-1.88, z=1.15)),
            aspectratio=dict(x=1.65, y=1.10, z=0.72),
        ),
    )

    return fig


def create_level_animation_3d(
    best_result_df: pd.DataFrame,
    reservoir_params: Dict[str, Any],
) -> go.Figure:
    """
    水位过程动画：使用同一套“工程沙盘”视觉语言，但只保留地形+动态水面+控制线。
    """
    if best_result_df is None or best_result_df.empty:
        return go.Figure()

    dead_level = _safe_float(reservoir_params.get("dead_level", 100.0), 100.0)
    flood_limit = _safe_float(reservoir_params.get("flood_limit_level", 120.0), 120.0)
    flood_high = _safe_float(reservoir_params.get("flood_high_level", 125.0), 125.0)

    df = best_result_df.copy()
    if "time_hour" not in df.columns or "water_level_m" not in df.columns:
        return go.Figure()

    if len(df) > 24:
        idx = np.linspace(0, len(df) - 1, 24).astype(int)
        df = df.iloc[idx].copy()

    z_limit = _level_to_scene_z(flood_limit, dead_level)
    z_high = _level_to_scene_z(flood_high, dead_level)
    z_max = max(z_high + 2.2, _level_to_scene_z(df["water_level_m"].max(), dead_level) + 2.2, 9)

    # 地形
    x = np.linspace(-9.8, 1.0, 80)
    y = np.linspace(-5.2, 5.2, 58)
    X, Y = np.meshgrid(x, y)
    terrain = (
        0.25
        + 0.075 * np.abs(Y) ** 1.65
        + 0.012 * (X + 4.2) ** 2
        - 0.62 * np.exp(-((X + 1.2) ** 2) / 10.0) * np.exp(-(Y ** 2) / 10.0)
    )
    terrain = np.clip(terrain, 0.0, z_max - 0.5)

    xr = np.linspace(-9.3, -0.35, 64)
    yr = np.linspace(-4.6, 4.6, 42)
    XR, YR = np.meshgrid(xr, yr)

    def water_surface(level: float):
        z = _level_to_scene_z(level, dead_level)
        return np.full_like(XR, z) + 0.028 * np.sin(XR * 1.7 + YR * 0.8)

    first_level = float(df.iloc[0]["water_level_m"])
    first_hour = float(df.iloc[0]["time_hour"])

    fig = go.Figure(
        data=[
            go.Surface(
                x=X, y=Y, z=terrain,
                colorscale=[
                    [0.00, "rgb(49, 68, 58)"],
                    [0.55, "rgb(87, 100, 76)"],
                    [1.00, "rgb(143, 143, 111)"],
                ],
                opacity=1.0,
                showscale=False,
                name="峡谷地形",
                hoverinfo="skip",
            ),
            go.Surface(
                x=XR, y=YR, z=water_surface(first_level),
                colorscale=[
                    [0.00, "rgb(6, 82, 118)"],
                    [0.55, "rgb(24, 143, 174)"],
                    [1.00, "rgb(92, 205, 222)"],
                ],
                opacity=0.78,
                showscale=False,
                name="动态水面",
            ),
            go.Scatter3d(
                x=[-9.2, -0.45, -0.45, -9.2, -9.2],
                y=[-4.5, -4.5, 4.5, 4.5, -4.5],
                z=[z_limit] * 5,
                mode="lines",
                line=dict(width=6, color="rgb(255, 204, 84)"),
                name="汛限水位",
            ),
            go.Scatter3d(
                x=[-9.2, -0.45, -0.45, -9.2, -9.2],
                y=[-4.5, -4.5, 4.5, 4.5, -4.5],
                z=[z_high] * 5,
                mode="lines",
                line=dict(width=7, color="rgb(255, 92, 92)"),
                name="防洪高水位",
            ),
        ]
    )

    frames = []
    for _, row in df.iterrows():
        level = float(row["water_level_m"])
        hour = float(row["time_hour"])
        frames.append(
            go.Frame(
                data=[
                    go.Surface(
                        x=XR, y=YR, z=water_surface(level),
                        colorscale=[
                            [0.00, "rgb(6, 82, 118)"],
                            [0.55, "rgb(24, 143, 174)"],
                            [1.00, "rgb(92, 205, 222)"],
                        ],
                        opacity=0.78,
                        showscale=False,
                        name="动态水面",
                    )
                ],
                name=f"{hour:.0f} h",
                layout=go.Layout(
                    title_text=f"三维水位过程动画｜t = {hour:.0f} h，水位 = {level:.2f} m"
                ),
            )
        )

    fig.frames = frames

    fig.update_layout(
        title=f"三维水位过程动画｜t = {first_hour:.0f} h，水位 = {first_level:.2f} m",
        height=630,
        margin=dict(l=0, r=0, b=0, t=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgb(36, 56, 72)"),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="库区方向", showbackground=False, gridcolor="rgba(52, 84, 110, 0.18)", color="rgb(36,56,72)"),
            yaxis=dict(title="横向", showbackground=False, gridcolor="rgba(52, 84, 110, 0.18)", color="rgb(36,56,72)"),
            zaxis=dict(title="相对高程", showbackground=False, gridcolor="rgba(52, 84, 110, 0.18)", color="rgb(36,56,72)", range=[0, z_max]),
            camera=dict(eye=dict(x=1.35, y=-1.70, z=1.05)),
            aspectratio=dict(x=1.45, y=1.0, z=0.62),
        ),
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 0.02,
                "buttons": [
                    {
                        "label": "播放",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 500, "redraw": True}, "fromcurrent": True}],
                    },
                    {
                        "label": "暂停",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "steps": [
                    {
                        "label": fr.name,
                        "method": "animate",
                        "args": [[fr.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                    }
                    for fr in frames
                ],
                "x": 0.15,
                "y": 0.02,
                "len": 0.78,
                "currentvalue": {"prefix": "时间：", "font": {"color": "rgb(36,56,72)"}},
            }
        ],
    )

    return fig
