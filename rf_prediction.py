# -*- coding: utf-8 -*-
"""
模块一：随机森林多指标预测（跨国面板，大样本）
独立功能文件，由 app.py 调用，返回指标结果与图表。

数据：世界银行 WDI 跨国面板（200+ 国家 × 2019—2025）
任务：用宏观与数字基础设施特征，同时预测两个数字贸易指标
      ① ICT服务出口  ② 服务出口总额
划分：按国家分组划分（GroupShuffleSplit），同一国家不会同时出现在训练集与测试集，
      避免"同年同国"信息泄露导致 R² 虚高。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score

from panel_data import load_panel, FEATURES, TARGETS


def run_prediction(n_estimators=200, test_size=0.25, random_state=2026):
    df = load_panel()

    X = df[FEATURES]
    Y = df[[t + "_log" for t in TARGETS]].values
    groups = df["iso3"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, Y, groups))

    model = RandomForestRegressor(
        n_estimators=n_estimators, min_samples_leaf=2, random_state=random_state, n_jobs=-1
    )
    model.fit(X.iloc[train_idx], Y[train_idx])
    Y_pred = model.predict(X.iloc[test_idx])
    Y_true = Y[test_idx]

    r2 = r2_score(Y_true, Y_pred)
    # 还原到百万美元尺度，计算相对误差（中位数更稳健，不受小国极小基数影响）
    true_mn = 10 ** Y_true
    pred_mn = 10 ** Y_pred
    ape = np.abs(pred_mn - true_mn) / true_mn * 100
    mdape = float(np.median(ape))

    importance = pd.Series(model.feature_importances_, index=FEATURES)

    # 图1：预测值 vs 真实值（对数尺度，两个指标）
    fig1, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    titles = ["ICT Service Exports (log10, mn USD)", "Total Service Exports (log10, mn USD)"]
    for i, ax in enumerate(axes):
        ax.scatter(Y_true[:, i], Y_pred[:, i], s=16, alpha=0.45, color="#2563eb", edgecolors="none")
        lo = min(Y_true[:, i].min(), Y_pred[:, i].min())
        hi = max(Y_true[:, i].max(), Y_pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(titles[i], fontsize=10)
        ax.grid(alpha=0.25)
    fig1.tight_layout()

    # 图2：特征重要性
    fig2, ax = plt.subplots(figsize=(7.2, 4.2))
    importance.sort_values().plot(kind="barh", ax=ax, color="#16a34a")
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    ax.grid(alpha=0.25, axis="x")
    fig2.tight_layout()

    result = {
        "r2": round(float(r2), 3),
        "mdape": round(mdape, 1),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_countries": int(df["iso3"].nunique()),
        "importance": importance.round(3).sort_values(ascending=False).to_dict(),
    }
    return result, fig1, fig2