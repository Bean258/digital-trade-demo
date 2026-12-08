# -*- coding: utf-8 -*-
"""
构建跨国面板数据集（世界银行公开数据）
用于扩大机器学习建模样本量。

指标（World Bank WDI，2026-11-11 更新版本）：
  BX.GSR.CCIS.CD  ICT服务出口（现价美元）        -> 预测目标1
  BX.GSR.NFSV.CD  服务出口总额（现价美元）
  BX.GSR.CCIS.ZS  ICT服务出口占服务出口比重(%)
  NY.GDP.MKTP.CD  GDP（现价美元）
  NY.GDP.PCAP.CD  人均GDP（现价美元）
  IT.NET.USER.ZS  互联网使用率(%)
  IT.NET.BBND.P2  固定宽带订阅（每百人）
  IT.CEL.SETS.P2  移动电话订阅（每百人）
  NE.TRD.GNFS.ZS  贸易占GDP比重(%)
  SP.POP.TOTL     总人口
  SL.TLF.CACT.ZS  劳动力参与率(%)
"""
import json
import subprocess
import time
import pandas as pd

INDICATORS = {
    "BX.GSR.CCIS.CD": "ict_service_exports",
    "BX.GSR.NFSV.CD": "service_exports",
    "BX.GSR.CCIS.ZS": "ict_share_service",
    "NY.GDP.MKTP.CD": "gdp",
    "NY.GDP.PCAP.CD": "gdp_per_capita",
    "IT.NET.USER.ZS": "internet_users",
    "IT.NET.BBND.P2": "broadband",
    "IT.CEL.SETS.P2": "mobile",
    "NE.TRD.GNFS.ZS": "trade_gdp",
    "SP.POP.TOTL": "population",
    "SL.TLF.CACT.ZS": "labor_force",
}

YEARS = "2019:2025"
BASE = "https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=20000&date=" + YEARS


def fetch_indicator(code: str):
    url = BASE.format(ind=code)
    raw = subprocess.run(
        ["curl", "-s", "--max-time", "90", url],
        capture_output=True, text=True, check=True
    ).stdout
    payload = json.loads(raw)
    rows = payload[1] if len(payload) > 1 else []
    out = []
    for item in rows:
        if item.get("value") is None:
            continue
        iso = item["countryiso3code"]
        if not iso:          # 跳过区域/收入组等聚合项
            continue
        out.append({
            "iso3": iso,
            "country": item["country"]["value"],
            "year": int(item["date"]),
            "value": float(item["value"]),
        })
    return pd.DataFrame(out)


def main():
    frames = []
    for code, name in INDICATORS.items():
        df = fetch_indicator(code)
        df = df.rename(columns={"value": name})[["iso3", "year", name]]
        frames.append(df)
        print(f"{code:18s} {name:20s} {len(df):5d} 条")
        time.sleep(0.4)

    panel = frames[0]
    for f in frames[1:]:
        panel = panel.merge(f, on=["iso3", "year"], how="outer")

    # 补回国家名称
    names = fetch_indicator("NY.GDP.MKTP.CD")[["iso3", "country"]].drop_duplicates("iso3")
    panel = panel.merge(names, on="iso3", how="left")

    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    panel.to_csv("/home/user/Doubao/chats/246436105084674/digital_trade_demo/panel_raw.csv", index=False)
    print("\n合并后总行数:", len(panel))
    print("国家数:", panel["iso3"].nunique())
    print("年份:", sorted(panel["year"].unique()))
    print("各指标非空数:")
    print(panel[list(INDICATORS.values())].notna().sum())


if __name__ == "__main__":
    main()