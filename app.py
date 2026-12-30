# -*- coding: utf-8 -*-
"""
Streamlit 主交互界面
- 调用两个独立功能模块：rf_prediction.py / trade_analysis.py
- 侧边栏参数可调，支持修改后重算
- 左下角显示版本号、日期、作者
- 界面内标注官方数据来源与参考文献（见 sources.py）
"""
import streamlit as st
import pandas as pd
from rf_prediction import run_prediction
from trade_analysis import run_analysis
from future_scenario import run_future_scenario, SCENARIO_PRESETS
from trade_data import load_raw_data
from panel_data import summarize as panel_summary
from sources import DATA_SOURCES, REFERENCES

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="数字贸易机器学习演示",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_VERSION = "v2.0"
APP_DATE = "2026-12-08"
APP_AUTHOR = "24001076黄飞澜"

# ---------- 侧边栏：模块切换 ----------
st.sidebar.title("功能导航")
module = st.sidebar.radio(
    "选择功能模块",
    ["随机森林多指标预测", "未来情景预测", "数字贸易数据统计分析"],
)


def render_data_sources():
    """在界面中展示官方数据来源、链接与口径说明。"""
    st.subheader("数据来源与口径说明")
    for src in DATA_SOURCES:
        st.markdown(f"**{src['agency']}**：{src['title']}")
        st.markdown(f"　- 链接：{src['url']}")
        st.markdown(f"　- 口径：{src['note']}")


# ================= 模块一：随机森林预测（跨国面板） =================
if module == "随机森林多指标预测":
    st.header("模块一：随机森林多指标预测")
    st.caption("数据基础：世界银行 WDI 跨国面板；按国家分组划分训练集与测试集，避免信息泄露。")

    info = panel_summary()
    st.markdown(
        f"样本规模：**{info['rows']} 条观测**，覆盖 **{info['countries']} 个国家**，年份 {info['years']}。"
    )

    n_estimators = st.sidebar.slider("决策树数量", 50, 400, 200, step=50)
    test_size = st.sidebar.slider("测试集比例", 0.15, 0.4, 0.25, step=0.05)

    if st.sidebar.button("重新运行预测"):
        st.session_state["rf"] = run_prediction(n_estimators, test_size)

    if "rf" not in st.session_state:
        st.session_state["rf"] = run_prediction(n_estimators, test_size)

    result, fig1, fig2 = st.session_state["rf"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("决定系数 R²", result["r2"])
    col2.metric("中位相对误差", f"{result['mdape']}%")
    col3.metric("训练 / 测试样本", f"{result['n_train']} / {result['n_test']}")
    col4.metric("覆盖国家数", result["n_countries"])

    st.subheader("预测值与真实值对比")
    st.caption("横轴真实值、纵轴预测值，红色虚线为完全预测线；点越贴近虚线说明越准。")
    st.pyplot(fig1, use_container_width=True)

    st.subheader("特征重要性")
    st.pyplot(fig2, use_container_width=True)

    with st.expander("特征重要性明细"):
        st.write(pd.Series(result["importance"]).rename("Importance"))

    with st.expander("数据来源与说明"):
        src = DATA_SOURCES[2]
        st.markdown(f"**{src['agency']}**：{src['title']}")
        st.markdown(f"　- 链接：{src['url']}")
        st.markdown(f"　- 口径：{src['note']}")

# ================= 模块二：未来情景预测 =================
elif module == "未来情景预测":
    st.header("模块二：2026—2030 年未来情景预测")
    st.caption("基于历史跨国面板训练随机森林，并对全球汇总和中国分别进行情景外推。")

    st.sidebar.markdown("### 情景参数")
    scenario_name = st.sidebar.selectbox(
        "快捷情景",
        list(SCENARIO_PRESETS.keys()),
        index=1,
        help="选择后会自动填入下方参数，也可以继续手动拖动调整。",
    )
    preset = SCENARIO_PRESETS[scenario_name]

    gdp_growth = st.sidebar.slider(
        "GDP 年均增速（%）",
        0.0,
        8.0,
        float(preset["gdp_growth"]),
        step=0.1,
    )
    digital_growth = st.sidebar.slider(
        "数字化指标年均增速（%）",
        0.0,
        6.0,
        float(preset["digital_growth"]),
        step=0.1,
    )
    population_growth = st.sidebar.slider(
        "人口年均增速（%）",
        -1.0,
        1.0,
        float(preset["population_growth"]),
        step=0.1,
    )
    trade_openness_change = st.sidebar.slider(
        "贸易开放度年均变化（百分点）",
        -1.0,
        1.0,
        float(preset["trade_openness_change"]),
        step=0.1,
    )
    future_trees = st.sidebar.slider("随机森林决策树数量", 100, 500, 300, step=50)

    if st.sidebar.button("重新运行情景预测"):
        st.session_state["future"] = run_future_scenario(
            gdp_growth=gdp_growth,
            digital_growth=digital_growth,
            population_growth=population_growth,
            trade_openness_change=trade_openness_change,
            n_estimators=future_trees,
        )

    cache_key = (
        gdp_growth,
        digital_growth,
        population_growth,
        trade_openness_change,
        future_trees,
    )
    if "future" not in st.session_state or st.session_state.get("future_key") != cache_key:
        st.session_state["future"] = run_future_scenario(
            gdp_growth=gdp_growth,
            digital_growth=digital_growth,
            population_growth=population_growth,
            trade_openness_change=trade_openness_change,
            n_estimators=future_trees,
        )
        st.session_state["future_key"] = cache_key

    future_summary, global_fig, china_fig, future_meta = st.session_state["future"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Countries", future_meta["n_countries"])
    col2.metric("Base years", future_meta["base_years"])
    col3.metric("Forecast period", future_meta["future_years"])
    col4.metric("Decision trees", future_meta["model_trees"])

    st.info(
        "这是基于假设变量的情景测算，不是官方预测。未来 GDP、人口、数字化水平和贸易开放度均由页面参数设定；"
        "预测区间来自随机森林各棵树的结果分布，不等同于严格的统计置信区间，也未完整纳入地缘冲突、政策突变等外部冲击。"
    )

    st.subheader("Global: Historical Values and Scenario Forecasts")
    st.pyplot(global_fig, use_container_width=True)

    st.subheader("China: Historical Values and Scenario Forecasts")
    st.pyplot(china_fig, use_container_width=True)

    st.subheader("Forecast Table")
    display_cols = [
        "Scope",
        "Indicator",
        "Year",
        "Type",
        "Value (USD billion)",
        "Lower bound (USD billion)",
        "Upper bound (USD billion)",
    ]
    st.dataframe(future_summary[display_cols], use_container_width=True, hide_index=True)

    with st.expander("Current Scenario Parameters"):
        st.json(future_meta["params"])

# ================= 模块三：数字贸易数据分析（中国官方数据） =================
else:
    st.header("模块三：数字贸易统计与相关性分析")
    st.caption("数据基础：海关总署、商务部发布的官方年度统计序列。")

    round_digits = st.sidebar.slider("小数位数", 1, 4, 2)

    if st.sidebar.button("重新运行分析"):
        st.session_state["ta"] = run_analysis(round_digits)

    if "ta" not in st.session_state:
        st.session_state["ta"] = run_analysis(round_digits)

    summary, corr, fig1, fig2, fig3 = st.session_state["ta"]

    st.subheader("官方原始数据")
    st.dataframe(load_raw_data(), use_container_width=True)

    render_data_sources()
    st.info("说明：本模块为中国官方年度宏观序列，仅 6—7 个年度点，用于展示统计特征与趋势，不作为计量结论。")

    st.subheader("描述性统计")
    st.dataframe(summary, use_container_width=True)

    st.subheader("相关性热力图")
    st.pyplot(fig1, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("年度规模对比")
        st.pyplot(fig2, use_container_width=True)
    with col_b:
        st.subheader("历史趋势")
        st.pyplot(fig3, use_container_width=True)

# ---------- 参考文献（折叠面板） ----------
with st.expander("参考文献（2022—2026，共 8 篇，外文 5 篇）"):
    for ref in REFERENCES:
        st.markdown(ref)

# ---------- 左下角版本信息 ----------
st.sidebar.divider()
st.sidebar.caption(f"{APP_VERSION} | {APP_DATE} | 作者：{APP_AUTHOR}")
#（注：内容由AI生成）