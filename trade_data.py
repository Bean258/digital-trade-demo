# -*- coding: utf-8 -*-
"""
真实数据：中国数字贸易相关年度宏观统计序列
数据来源：
  [1] 海关总署《2018-2026年上半年跨境电商进出口总体情况表》
      http://www.customs.gov.cn/tjs/2026-10/13/article_2026101317012726877.html
  [2] 商务部《中国数字贸易发展报告》表6 2016-2024年中国可数字化交付服务进出口规模
      https://pictradeinservices.mofcom.gov.cn/file/20250929/24601759135509541.pdf
字段说明：
  cross_border_ecom  跨境电商进出口总值（亿元人民币）
  digital_services   可数字化交付服务进出口额（亿美元）
  export_cb           跨境电商出口（亿元）
  import_cb           跨境电商进口（亿元）
说明：样本为年度宏观序列，样本量小，仅用于课堂演示算法流程与趋势对比。
"""
import pandas as pd

# 官方原始年度数据（2019-2025）
_RAW = [
    # 年份, 跨境电商进出口, 跨境电商出口, 跨境电商进口, 数字服务进出口(亿美元)
    (2019, 12903,  7981, 4922, 2724.0),
    (2020, 16220, 10850, 5370, 2947.6),
    (2021, 19237, 13918, 5319, 3605.2),
    (2022, 20599, 15321, 5278, 3727.1),
    (2023, 23744, 18409, 5335, 3859.0),
    (2024, 27072, 21520, 5552, 4067.2),
    (2025, 28374, 22672, 5702, None),
]

COLUMNS = ["year", "cross_border_ecom", "export_cb", "import_cb", "digital_services"]


def load_raw_data() -> pd.DataFrame:
    """返回官方原始年度数据。"""
    df = pd.DataFrame(_RAW, columns=COLUMNS)
    return df


def load_panel_data() -> pd.DataFrame:
    """
    构造建模面板：滞后一期特征 + 同比增速。
    以 t 年的滞后变量预测 t 年的贸易指标（时间序列滞后特征）。
    丢弃因滞后产生的空值行。
    """
    df = load_raw_data().sort_values("year").reset_index(drop=True)

    # 滞后一期特征（上一年规模）
    df["ecom_lag1"] = df["cross_border_ecom"].shift(1)
    df["svc_lag1"] = df["digital_services"].shift(1)

    # 同比增速（%），不向前填充缺失值
    df["ecom_yoy"] = df["cross_border_ecom"].pct_change(fill_method=None) * 100
    df["svc_yoy"] = df["digital_services"].pct_change(fill_method=None) * 100

    # 建模面板：剔除滞后特征、目标值含缺失的行（2025 数字服务缺失）
    panel = df.dropna(subset=["ecom_lag1", "svc_lag1", "digital_services"]).reset_index(drop=True)
    return panel
