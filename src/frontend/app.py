"""Streamlit 前端入口：因果鲁棒性故障诊断系统。

运行：python -m streamlit run src/frontend/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="因果鲁棒性故障诊断",
    page_icon=":material/verified:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page("app_pages/diagnose.py", title="诊断",
                icon=":material/troubleshoot:", default=True),
        st.Page("app_pages/experiments.py", title="实验总览",
                icon=":material/analytics:"),
        st.Page("app_pages/memory.py", title="异构记忆图",
                icon=":material/hub:"),
    ]
)

page.run()
