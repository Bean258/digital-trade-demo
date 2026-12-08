# -*- coding: utf-8 -*-
"""
模块二：数字贸易数据统计与相关性分析（基于官方真实年度序列）
独立功能文件，由 app.py 调用，返回统计摘要与可视化图表。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from trade_data import load_raw_data


def run_analysis(round_digits=2, random_state=2026):
    """输出描述性统计、相关性热力图、指标对比柱状图、趋势分布图。"""
    df = load_raw_data()

    # 用于相关性分析的数值指标（剔除年份与缺失值）
    numeric_cols = ["cross_border_ecom", "export_cb", "import_cb", "digital_services"]
    corr_df = df[numeric_cols].dropna()

    # 1. 描述性统计
    summary = df[numeric_cols].describe().round(round_digits)

    # 2. 相关性热力图
    fig1, ax = plt.subplots(figsize=(7, 5.5))
    corr = corr_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("Indicator Correlation Heatmap")
    fig1.tight_layout()

    # 3. 各指标历年规模对比柱状图（双轴：亿元 / 亿美元）
    fig2, ax1 = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(df["year"]))
    width = 0.35
    ax1.bar(x - width/2, df["cross_border_ecom"], width,
            label="Cross-border E-com (100M CNY)", color="#7c3aed")
    ax1.set_ylabel("Cross-border E-com (100M CNY)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["year"])
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, df["digital_services"], width,
            label="Digital Services (100M USD)", color="#0891b2")
    ax2.set_ylabel("Digital Services (100M USD)")
    ax1.set_title("Annual Scale Comparison")
    fig2.tight_layout()

    # 4. 趋势折线图（核心指标历年走势）
    fig3, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(df["year"], df["cross_border_ecom"], marker="o",
            label="Cross-border E-com (100M CNY)", color="#7c3aed")
    ax.plot(df["year"], df["export_cb"], marker="s",
            label="E-com Export (100M CNY)", color="#16a34a")
    ax.plot(df["year"], df["import_cb"], marker="^",
            label="E-com Import (100M CNY)", color="#f59e0b")
    ax.set_title("Historical Trend of Digital Trade Indicators")
    ax.set_xlabel("Year")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig3.tight_layout()

    return summary, corr.round(round_digits), fig1, fig2, fig3
