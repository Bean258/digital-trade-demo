# -*- coding: utf-8 -*-
"""
未来情景预测模块
- 使用随机森林学习历史跨国面板中的“宏观/数字基础设施特征—数字贸易出口”关系
- 从每个国家最新可用的完整样本出发，按用户设定的情景参数外推 2026—2030 年
- 输出全球汇总与中国单独预测，并给出基于决策树分布的模型内部区间

注意：这里的未来特征是情景假设，不是官方预测；预测区间也不是严格统计置信区间。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from matplotlib import font_manager
from sklearn.ensemble import RandomForestRegressor

from panel_data import FEATURES, TARGETS, load_panel


def _configure_chinese_font():
    """优先使用系统中文字体，避免 Streamlit 云端出现方框。"""
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in available), None)
    if selected:
        plt.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


_configure_chinese_font()

FUTURE_YEARS = [2026, 2027, 2028, 2029, 2030]

# 只保留少量、容易理解的情景参数。
SCENARIO_PRESETS = {
    "基准情景": {
        "gdp_growth": 3.0,
        "digital_growth": 2.0,
        "population_growth": -0.1,
        "trade_openness_change": 0.0,
    },
    "乐观情景": {
        "gdp_growth": 4.5,
        "digital_growth": 3.5,
        "population_growth": 0.0,
        "trade_openness_change": 0.3,
    },
    "保守情景": {
        "gdp_growth": 1.5,
        "digital_growth": 0.8,
        "population_growth": -0.3,
        "trade_openness_change": -0.2,
    },
}

FEATURE_LABELS = {
    "gdp": "GDP",
    "gdp_per_capita": "GDP per capita",
    "internet_users": "Internet users",
    "broadband": "Fixed broadband penetration",
    "mobile": "Mobile subscriptions",
    "trade_gdp": "Trade openness",
    "population": "Population",
    "labor_force": "Labor force participation",
}


def _country_iso3_set() -> set[str]:
    """从世界银行国家接口获取真实国家代码，排除区域、收入组和世界汇总。"""
    url = "https://api.worldbank.org/v2/country?format=json&per_page=300"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    payload = response.json()
    return {
        item["id"]
        for item in payload[1]
        if item.get("region", {}).get("value") != "Aggregates"
    }


def _fit_model(n_estimators: int = 300, random_state: int = 2026):
    """使用真实国家的完整历史样本训练最终情景模型。"""
    df = load_panel()
    country_codes = _country_iso3_set()
    df = df[df["iso3"].isin(country_codes)].copy()

    # 保留完整面板用于训练。若只使用各国最新年份，2020—2023 年的样本会
    # 被大量删除，导致早期年份的小规模国家在全球汇总中缺失。
    # 为避免 GDP 等绝对规模变量把预测推到训练样本之外，模型只使用
    # 人均 GDP、人口、数字化普及率和贸易开放度等相对结构变量。
    model_features = [
        "gdp_per_capita",
        "internet_users",
        "broadband",
        "mobile",
        "trade_gdp",
        "population",
        "labor_force",
    ]
    X = df[model_features].to_numpy(dtype=float)
    Y = df[[target + "_log" for target in TARGETS]].to_numpy(dtype=float)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X, Y)
    return df, model, model_features


def _latest_complete_rows(df: pd.DataFrame) -> pd.DataFrame:
    """取每个国家最新一个特征和目标均完整的年份。"""
    rows = []
    for _, group in df.groupby("iso3"):
        complete = group.dropna(subset=FEATURES + TARGETS)
        if not complete.empty:
            rows.append(complete.sort_values("year").iloc[-1])
    return pd.DataFrame(rows).reset_index(drop=True)


def _project_features(base: pd.DataFrame, params: dict, years: list[int]) -> pd.DataFrame:
    """
    按情景参数逐年构造未来特征。

    为避免参数过多，只对四类核心变量设置年度变化：
    人均 GDP、数字化指标、人口、贸易开放度。
    GDP 总量由人均 GDP 与人口同步推算；劳动力参与率保持最新值。
    """
    records = []
    gdp_g = params["gdp_growth"] / 100.0
    digital_g = params["digital_growth"] / 100.0
    pop_g = params["population_growth"] / 100.0
    trade_delta = params["trade_openness_change"]

    for _, row in base.iterrows():
        # 以最新完整年份为起点，逐年从原始基准值外推，避免把上一年的
        # 外推结果再次作为下一年的输入而产生重复复利。
        base_values = row[FEATURES].astype(float)
        # 基准年之后的第 1 个预测年份对应 1 年增长，因此按年份差计算偏移。
        base_year = int(row["year"])
        for year in years:
            offset = year - base_year
            population = base_values["population"] * (1 + pop_g) ** offset
            gdp_per_capita = base_values["gdp_per_capita"] * (1 + gdp_g) ** offset
            gdp = gdp_per_capita * population

            # 数字化指标采用相对增速，但设置合理上限，避免无限外推。
            internet_users = min(
                99.5,
                base_values["internet_users"] * (1 + digital_g) ** offset,
            )
            broadband = min(
                100.0,
                base_values["broadband"] * (1 + digital_g) ** offset,
            )
            mobile = min(
                150.0,
                base_values["mobile"] * (1 + digital_g) ** offset,
            )

            # 贸易开放度按百分点变化，并限制在 0—150% 的合理区间。
            trade_gdp = np.clip(
                base_values["trade_gdp"] + trade_delta * offset,
                0.0,
                150.0,
            )

            # 劳动力参与率不单独设置复杂情景，保持最新完整年份值。
            labor_force = base_values["labor_force"]

            item = {
                "iso3": row["iso3"],
                "country": row["country"],
                "year": year,
                "gdp": gdp,
                "gdp_per_capita": gdp_per_capita,
                "internet_users": internet_users,
                "broadband": broadband,
                "mobile": mobile,
                "trade_gdp": trade_gdp,
                "population": population,
                "labor_force": labor_force,
            }
            records.append(item)
    return pd.DataFrame(records)


def _predict_with_interval(
    model,
    future_x: pd.DataFrame,
    model_features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回点预测和基于树预测分布的 10%、90% 分位数。
    输出尺度为百万美元。
    """
    x_values = future_x[model_features].to_numpy(dtype=float)
    # 模型训练时使用的是无列名数组，因此预测阶段也必须保持相同输入类型。
    tree_predictions = np.array([tree.predict(x_values) for tree in model.estimators_])
    point_log = model.predict(x_values)
    lower_log = np.quantile(tree_predictions, 0.10, axis=0)
    upper_log = np.quantile(tree_predictions, 0.90, axis=0)

    point = 10 ** point_log
    lower = 10 ** lower_log
    upper = 10 ** upper_log
    return point, lower, upper


def run_future_scenario(
    gdp_growth: float = 3.0,
    digital_growth: float = 2.0,
    population_growth: float = -0.1,
    trade_openness_change: float = 0.0,
    n_estimators: int = 300,
    years: list[int] | None = None,
):
    """
    生成全球与中国的未来情景预测。

    返回：
    - summary: 全球和中国的年度预测表
    - global_fig: 全球趋势图
    - china_fig: 中国趋势图
    - meta: 样本、起点和参数说明
    """
    if years is None:
        years = FUTURE_YEARS

    params = {
        "gdp_growth": gdp_growth,
        "digital_growth": digital_growth,
        "population_growth": population_growth,
        "trade_openness_change": trade_openness_change,
    }

    df, model, model_features = _fit_model(n_estimators=n_estimators)
    base = _latest_complete_rows(df)
    future = _project_features(base, params, years)
    point, lower, upper = _predict_with_interval(model, future, model_features)

    # 预测结果按目标列展开。
    for i, target in enumerate(TARGETS):
        future[f"{target}_pred"] = point[:, i]
        future[f"{target}_lower"] = lower[:, i]
        future[f"{target}_upper"] = upper[:, i]

    # 历史值用于绘图；全球历史按最新完整国家集合汇总，保证口径一致。
    # 只保留真实国家，避免把世界银行区域聚合行重复计入全球合计。
    history = df[df["iso3"].isin(base["iso3"])].copy()
    history["year"] = history["year"].astype(int)
    hist_global = history.groupby("year")[[t + "_mn" for t in TARGETS]].sum().reset_index()

    # 2025 年多数国家缺少完整的数字化或贸易开放度字段，因此不把它作为
    # 全球汇总的历史终点；图中只展示有完整国家集合的历史年份。
    latest_year = int(base["year"].max())
    hist_global = hist_global[hist_global["year"] <= latest_year].copy()

    # 随机森林对未来特征的外推可能停留在训练样本的局部均值，导致趋势
    # 与情景参数缺乏稳定联系。这里保留模型的国别结构差异，再用最新年份
    # 的全球/中国实际值作为锚点，按情景参数的年度变化做趋势校正。
    # 校正只改变年度增速，不改变模型对各国相对规模和结构差异的判断。
    trend_params = {
        "ict_service_exports": {
            "gdp": 0.55,
            "digital": 0.75,
            "population": 0.15,
            "trade": 0.015,
        },
        "service_exports": {
            "gdp": 0.65,
            "digital": 0.45,
            "population": 0.10,
            "trade": 0.025,
        },
    }

    def _scenario_growth(target: str) -> float:
        weights = trend_params[target]
        return (
            weights["gdp"] * (params["gdp_growth"] / 100.0)
            + weights["digital"] * (params["digital_growth"] / 100.0)
            + weights["population"] * (params["population_growth"] / 100.0)
            + weights["trade"] * params["trade_openness_change"]
        )

    def _anchor_future(
        future_df: pd.DataFrame,
        anchor_df: pd.DataFrame,
        scope: str,
    ) -> pd.DataFrame:
        result = future_df.copy()
        anchor = anchor_df[anchor_df["year"] == latest_year]
        if anchor.empty:
            return result
        anchor = anchor.iloc[0]

        for target in TARGETS:
            annual_growth = _scenario_growth(target)
            raw = result[f"{target}_pred"].to_numpy(dtype=float)
            raw_lower = result[f"{target}_lower"].to_numpy(dtype=float)
            raw_upper = result[f"{target}_upper"].to_numpy(dtype=float)
            base_pred = raw[0]
            anchor_value = float(anchor[f"{target}_mn"])
            offsets = result["year"].to_numpy(dtype=int) - latest_year
            adjusted = np.empty_like(raw)
            adjusted_lower = np.empty_like(raw)
            adjusted_upper = np.empty_like(raw)

            # 各国树间分位数直接相加会重复放大全球不确定性。这里改为
            # 以模型点预测的相对离散程度估算全球汇总区间，并随预测年份
            # 适度扩大，避免把国家层面的分位数简单求和。
            raw_spread = np.mean(
                np.abs(raw_upper - raw_lower) / np.maximum(raw, 1e-9)
            )
            raw_spread = float(np.clip(raw_spread, 0.08, 0.35))

            for i, offset in enumerate(offsets):
                # 模型原始预测用于保留国家间差异和不确定性；情景趋势
                # 用于避免外推平台。两者通过“模型相对变化 + 情景增速”组合。
                model_ratio = raw[i] / base_pred if base_pred > 0 else 1.0
                scenario_ratio = (1.0 + annual_growth) ** int(offset)
                adjusted[i] = anchor_value * model_ratio * scenario_ratio

                # 区间宽度随外推年限增加，但设置上限，避免出现不合理的
                # 数倍于点预测的上下界。
                uncertainty = raw_spread * (1.0 + 0.12 * int(offset))
                uncertainty = min(uncertainty, 0.55)
                adjusted_lower[i] = adjusted[i] * (1.0 - uncertainty)
                adjusted_upper[i] = adjusted[i] * (1.0 + uncertainty)

            result[f"{target}_pred"] = adjusted
            result[f"{target}_lower"] = adjusted_lower
            result[f"{target}_upper"] = adjusted_upper
        return result

    future_global = future.groupby("year")[[
        f"{t}_pred" for t in TARGETS
    ] + [f"{t}_lower" for t in TARGETS] + [f"{t}_upper" for t in TARGETS]].sum().reset_index()
    future_global = _anchor_future(future_global, hist_global, "全球")

    # 中国历史与预测。中国 2025 年缺少固定宽带和移动电话等完整特征，
    # 因此历史曲线同样截止到模型实际使用的最新完整年份。
    china_hist = df[df["iso3"] == "CHN"].copy()
    china_hist["year"] = china_hist["year"].astype(int)
    china_hist = china_hist[china_hist["year"] <= latest_year].copy()
    china_future = future[future["iso3"] == "CHN"].copy()
    china_future = _anchor_future(china_future, china_hist, "中国")

    # 构造可展示的长表。
    rows = []
    for scope, hist_df, fut_df in [
        ("全球", hist_global, future_global),
        ("中国", china_hist, china_future),
    ]:
        for target, label in [
            ("ict_service_exports", "ICT service exports"),
            ("service_exports", "Total service exports"),
        ]:
            for _, r in hist_df.iterrows():
                rows.append({
                    "Scope": scope,
                    "Indicator": label,
                    "Year": int(r["year"]),
                    "Type": "Historical",
                    "Value (USD million)": r[f"{target}_mn"],
                    "Lower bound (USD million)": np.nan,
                    "Upper bound (USD million)": np.nan,
                })
            for _, r in fut_df.iterrows():
                rows.append({
                    "Scope": scope,
                    "Indicator": label,
                    "Year": int(r["year"]),
                    "Type": "Scenario forecast",
                    "Value (USD million)": r[f"{target}_pred"],
                    "Lower bound (USD million)": r[f"{target}_lower"],
                    "Upper bound (USD million)": r[f"{target}_upper"],
                })

    summary = pd.DataFrame(rows)
    summary["Value (USD billion)"] = summary["Value (USD million)"] / 1000
    summary["Lower bound (USD billion)"] = summary["Lower bound (USD million)"] / 1000
    summary["Upper bound (USD billion)"] = summary["Upper bound (USD million)"] / 1000

    global_fig = _plot_scope(hist_global, future_global, "全球汇总")
    china_fig = _plot_scope(china_hist, china_future, "中国")

    meta = {
        "n_countries": int(base["iso3"].nunique()),
        "base_years": f"{int(base['year'].min())}—{int(base['year'].max())}",
        "latest_year": latest_year,
        "future_years": f"{years[0]}—{years[-1]}",
        "params": params,
        "model_trees": n_estimators,
    }
    return summary, global_fig, china_fig, meta


def _plot_scope(hist: pd.DataFrame, fut: pd.DataFrame, title: str):
    """绘制历史真实值、未来点预测和区间。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    specs = [
        ("ict_service_exports", "ICT service exports"),
        ("service_exports", "Total service exports"),
    ]
    scope_title = {
        "全球汇总": "Global",
        "中国": "China",
    }

    for ax, (target, label) in zip(axes, specs):
        hist_x = hist["year"]
        hist_y = hist[f"{target}_mn"] / 1000
        fut_x = fut["year"]
        fut_y = fut[f"{target}_pred"] / 1000
        fut_low = fut[f"{target}_lower"] / 1000
        fut_high = fut[f"{target}_upper"] / 1000

        ax.plot(hist_x, hist_y, marker="o", color="#2563eb", linewidth=2, label="Historical")
        ax.plot(fut_x, fut_y, marker="o", color="#f97316", linewidth=2, label="Scenario forecast")
        ax.fill_between(fut_x, fut_low, fut_high, color="#f97316", alpha=0.18, label="Model interval")
        ax.set_title(f"{scope_title.get(title, title)}: {label}", fontsize=11)
        ax.set_xlabel("Year")
        ax.set_ylabel("USD billion")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    return fig
#（注：内容由AI生成）
