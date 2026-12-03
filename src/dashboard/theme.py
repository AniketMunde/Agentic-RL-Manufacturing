"""Restrained industrial shell built on native Streamlit layouts."""
import streamlit as st

def apply():
    st.markdown('''<style>
    .block-container {padding:1.25rem 1.7rem 2rem;max-width:1620px}
    [data-testid="stAppViewContainer"] {background:#f5f7fa;color:#223247}
    [data-testid="stSidebar"] {background:#162535;color:#e4ebf3;min-width:230px;max-width:250px}
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#e4ebf3}
    h1 {font-size:1.55rem!important;font-weight:650!important;letter-spacing:-.03em}
    h2 {font-size:1.15rem!important;font-weight:600!important}
    h3 {font-size:.97rem!important;font-weight:600!important}
    [data-testid="stMetricValue"] {font-size:1.45rem;color:#194d77}
    .stButton>button {border-radius:4px;min-height:36px;border-color:#cbd5df;font-size:.88rem}
    .stButton>button[kind="primary"] {background:#285f8b;border-color:#285f8b;color:white}
    [data-testid="stExpander"] {background:white;border-color:#dce3e9}
    [data-testid="stDataFrame"] {border:1px solid #dce3e9;border-radius:3px}
    div[data-baseweb="select"]>div {border-radius:4px;background:white}
    [data-testid="stMainBlockContainer"] {overflow-x:hidden}
    [data-testid="stDataFrame"] {max-width:100%}
    @media(max-width:1000px){[data-testid="stHorizontalBlock"]{flex-wrap:wrap}[data-testid="column"]{min-width:260px;flex:1 1 260px}}
    .research-band {border-left:3px solid #3c759d;padding:.55rem .8rem;background:#edf3f8;font-size:.86rem;margin:.5rem 0 1rem}
    @media(max-width:1000px){.block-container{padding:1rem} [data-testid="stSidebar"]{min-width:180px;max-width:210px}}
    </style>''',unsafe_allow_html=True)

def navigation():
    with st.sidebar:
        st.markdown('### MANUFACTURING\nResearch operations')
        st.caption('LOCAL SIMULATION · CPU')
        page=st.radio('Navigation',['Overview','Mission Control','Predictive Planning','Model Evaluation','Diagnostics'],index=1)
        st.divider();st.caption('Development-validation workspace. No physical robot control or unrestricted training.')
    return page
