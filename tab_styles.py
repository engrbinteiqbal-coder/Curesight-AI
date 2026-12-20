import streamlit as st

TAB_CSS = """
<style>
/* ===== CURESIGHT RESULT TABS — LIGHT DESIGN, BLUE HOVER ===== */

/* Bar: light card, tabs spread evenly */
html body [data-testid="stTabs"] [role="tablist"],
html body [data-testid="stTabs"] [data-baseweb="tab-list"] {
    display: flex !important;
    justify-content: space-between !important;
    align-items: stretch !important;
    width: 100% !important;
    gap: 14px !important;
    padding: 10px !important;
    box-sizing: border-box !important;
    background: #FFFFFF !important;
    border: 1px solid #DCE7EE !important;
    border-radius: 18px !important;
    box-shadow: 0 6px 20px rgba(21, 53, 75, 0.08) !important;
    overflow-x: auto !important;
    scrollbar-width: none;
}

/* Hide Streamlit's default red underline */
html body [data-testid="stTabs"] [data-baseweb="tab-highlight"],
html body [data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
    height: 0 !important;
}

/* Each tab: equal width, readable dark text */
html body [data-testid="stTabs"] button[role="tab"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    min-height: 58px !important;
    margin: 0 !important;
    padding: 12px 16px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #F3F7FB !important;
    border: 1.5px solid #D5E3EE !important;
    border-radius: 14px !important;
    box-shadow: none !important;
    opacity: 1 !important;
    cursor: pointer !important;
    transition: transform .22s ease, background .22s ease,
                border-color .22s ease, box-shadow .22s ease !important;
}

html body [data-testid="stTabs"] button[role="tab"],
html body [data-testid="stTabs"] button[role="tab"] *,
html body [data-testid="stTabs"] button[role="tab"] p {
    color: #15354B !important;
    -webkit-text-fill-color: #15354B !important;
    font-size: 0.97rem !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}

/* Hover: blue */
html body [data-testid="stTabs"] button[role="tab"]:hover {
    background: linear-gradient(135deg, #E6F1FF 0%, #D2E6FF 100%) !important;
    border-color: #3B82F6 !important;
    transform: translateY(-3px) !important;
    box-shadow: 0 10px 22px rgba(59, 130, 246, 0.25) !important;
}

html body [data-testid="stTabs"] button[role="tab"]:hover,
html body [data-testid="stTabs"] button[role="tab"]:hover *,
html body [data-testid="stTabs"] button[role="tab"]:hover p {
    color: #1D4ED8 !important;
    -webkit-text-fill-color: #1D4ED8 !important;
}

/* Pressed */
html body [data-testid="stTabs"] button[role="tab"]:active {
    transform: translateY(0) scale(0.98) !important;
}

/* Selected: solid blue with white text */
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"]:hover {
    background: linear-gradient(135deg, #2563EB 0%, #138A8A 100%) !important;
    border-color: #2563EB !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 24px rgba(37, 99, 235, 0.35) !important;
}

html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"] *,
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"]:hover,
html body [data-testid="stTabs"] button[role="tab"][aria-selected="true"]:hover * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 800 !important;
}

/* Keyboard focus */
html body [data-testid="stTabs"] button[role="tab"]:focus-visible {
    outline: 3px solid rgba(59, 130, 246, 0.45) !important;
    outline-offset: 2px !important;
}

/* Mobile: scrollable row */
@media (max-width: 768px) {
    html body [data-testid="stTabs"] [role="tablist"] {
        justify-content: flex-start !important;
        gap: 9px !important;
    }
    html body [data-testid="stTabs"] button[role="tab"] {
        flex: 0 0 auto !important;
        min-width: max-content !important;
        padding: 10px 14px !important;
    }
    html body [data-testid="stTabs"] button[role="tab"] p {
        font-size: 0.84rem !important;
    }
}
</style>
"""


def apply_tab_styles():
    st.markdown(TAB_CSS, unsafe_allow_html=True)