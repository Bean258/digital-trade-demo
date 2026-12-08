# -*- coding: utf-8 -*-
"""
数据来源与参考文献（核实后著录）
- 数据来源：政府官方统计机构发布的公开年度序列
- 参考文献：2022—2026 年中外文文献，共 8 篇（外文 5 篇、中文 3 篇）
"""

# 数据来源：机构全称 / 文件名称 / 链接 / 口径说明
DATA_SOURCES = [
    {
        "agency": "中华人民共和国海关总署",
        "title": "2018—2026年上半年跨境电商进出口总体情况表",
        "url": "http://www.customs.gov.cn/tjs/2026-10/13/article_2026101317012726877.html",
        "note": "跨境电商进出口、出口、进口金额，单位：亿元人民币；海关调查统计口径。",
    },
    {
        "agency": "中华人民共和国商务部",
        "title": "《中国数字贸易发展报告》表6 2016—2024年中国可数字化交付服务进出口规模",
        "url": "https://pictradeinservices.mofcom.gov.cn/file/20250929/24601759135509541.pdf",
        "note": "可数字化交付服务进出口额，单位：亿美元；2025年数据尚未公布，记为缺失。",
    },
    {
        "agency": "世界银行（World Bank Open Data）",
        "title": "World Development Indicators：ICT服务出口、服务出口、GDP、互联网使用率、宽带与移动订阅、贸易依存度、人口等",
        "url": "https://data.worldbank.org/",
        "note": "跨国面板，2019—2025年，174个国家共972条可用观测；金额单位美元，建模时换算为百万美元并取对数。",
    },
]

# 参考文献（按首次引用顺序编号）
REFERENCES = [
    "[1] Stojkoski V, Koch P, Coll E, Hidalgo C A. Estimating digital product trade through corporate revenue data[J]. Nature Communications, 2024, 15: 5262.",
    "[2] Ma B, Xue Y, Chen J, Sun F. Meta-Learning Enhanced Trade Forecasting: A Neural Framework Leveraging Efficient Multicommodity STL Decomposition[J]. International Journal of Intelligent Systems, 2024, 2024: 6176898.",
    "[3] Xiang C, Ding L, Huang S. A graph-augmented dual-task forecasting framework using GAT-XGBoost for global ICT goods trade and export market opportunity identification[J]. Frontiers in Physics, 2026, 14: 1962015.",
    "[4] Rincon-Yanez D, Ounoughi C, Sellami B, Kalvet T, Tiits M, Senatore S, Ben Yahia S. Accurate prediction of international trade flows: Leveraging knowledge graphs and their embeddings[J]. Journal of King Saud University Computer and Information Sciences, 2023. arXiv:2310.11161.",
    "[5] Yue D Z. Heterogeneous Graph Neural Network for Predicting Bilateral Trade Flows with Diaspora Networks, Socio-Cultural, and Institutional Distances features[C]//Proceedings of the 2026 3rd International Conference on Machine Learning and Intelligent Computing (MLIC '26). New York: ACM, 2026. DOI: 10.1145/3829441.3829581.",
    "[6] 何润丫, 项凯标. 浅析基于机器学习对国际贸易的预测[J]. 电子商务评论, 2025, 15(5): 542-549.",
    "[7] 李亚波, 张振, 石彬. 数字贸易规则主导权博弈下“中式模板”的全球适配性水平研究:基于机器学习的跨国实证[J]. 世界经济研究, 2025(9).",
    "[8] Zhang Y W, Li X H. A Hybrid Machine Learning and Econometric Approach to Assessing Digital Economy's Impact on Export Trade: Evidence from the Pearl River Delta[C]//DEAI '26: Proceedings of the 2026 3rd Guangdong-Hong Kong-Macao Greater Bay Area International Conference on Digital Economy and Artificial Intelligence. New York: ACM, 2026: 811-818.",
]
