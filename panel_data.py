# -*- coding: utf-8 -*-
"""
跨国面板数据（世界银行公开数据 World Development Indicators）
用途：为随机森林多指标预测扩大样本量。

数据来源：World Bank Open Data, World Development Indicators.
https://data.worldbank.org/
指标口径：见 build_panel.py 中的 INDICATORS 说明；2026-11-11 更新版本。
"""
import os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(_HERE, "panel_raw.csv")

FEATURES = [
    "gdp",              # GDP（现价美元）
    "gdp_per_capita",   # 人均GDP
    "internet_users",   # 互联网使用率(%)
    "broadband",        # 固定宽带订阅（每百人）
    "mobile",           # 移动电话订阅（每百人）
    "trade_gdp",        # 贸易占GDP比重(%)
    "population",       # 总人口
    "labor_force",      # 劳动力参与率(%)
]

TARGETS = ["ict_service_exports", "service_exports"]


def load_panel() -> pd.DataFrame:
    """读取面板并剔除关键字段缺失行。"""
    df = pd.read_csv(CSV_PATH)
    need = FEATURES + TARGETS
    df = df.dropna(subset=need).reset_index(drop=True)
    # 目标换算为百万美元，并取对数压缩量纲跨度
    for t in TARGETS:
        df[t + "_mn"] = df[t] / 1e6
        df[t + "_log"] = np.log10(df[t + "_mn"].clip(lower=0.01))
    return df


def summarize() -> dict:
    """面板规模概览。"""
    df = load_panel()
    return {
        "rows": len(df),
        "countries": df["iso3"].nunique(),
        "years": f"{int(df['year'].min())}—{int(df['year'].max())}",
    }