# app.py
import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from agent.coordinator.coordinator import Coordinator
from agent.sql_agent.sql_agent import SQLAgent
from agent.rag_agent.rag_agent import RAGAgent
from agent.shared.models import AgentStatus
from qwen_llm import QwenLLM

# ── 页面配置 ──────────────────────────────────────────────────
st.set_page_config(
    page_title = "FitMind 健身助手",
    page_icon  = "🏃",
    layout     = "wide",
)

TABLE_SCHEMA = """
表：users（用户信息）
- id: INTEGER 主键
- name: TEXT 姓名
- gender: INTEGER 性别(0=女,1=男)
- sport_rank: INTEGER 运动等级(1=新手到5=专家)
- fitness_goal: INTEGER 训练目标(1=减脂,2=增肌,3=耐力提升)

表：workout_sessions（运动记录）
- id: INTEGER 主键
- user_id: INTEGER 用户ID
- sport_type: INTEGER 运动类型(1=跑步,2=骑行,3=游泳,4=力量训练)
- distance: REAL 距离(km)
- calories: REAL 消耗卡路里
- heart_rate_max: INTEGER 最高心率
- feeling: INTEGER 运动感受(1=轻松到5=非常费力)
"""

DOCS_DIR   = os.path.join(os.path.dirname(__file__), "agent/rag_agent/docs")
DB_PATH    = os.path.join(os.path.dirname(__file__), "chroma_db")
DB_SQL     = "E:/fitmind_project/fitmind.db"

# ── 初始化 Coordinator（只创建一次）─────────────────────────
@st.cache_resource
def get_coordinator():
    """
    @st.cache_resource：Streamlit 的单例缓存
    整个应用生命周期只创建一次，不会每次提问都重新初始化
    """
    with st.spinner("正在初始化系统..."):
        llm = QwenLLM(model="qwen-turbo")
        sql_agent = SQLAgent(
            llm          = llm,
            db_path      = DB_SQL,
            table_schema = TABLE_SCHEMA,
        )
        rag_agent = RAGAgent(
            llm      = llm,
            docs_dir = DOCS_DIR,
            db_path  = DB_PATH,
        )
        return Coordinator(llm=llm, sql_agent=sql_agent, rag_agent=rag_agent)

# ── 界面布局 ──────────────────────────────────────────────────
st.title("🏃 FitMind 健身智能助手")
st.caption("结合运动数据库和专业文档，用自然语言获取个性化健身建议")

# 侧边栏：示例问题
with st.sidebar:
    st.header("💡 示例问题")
    st.markdown("**数据查询（→ SQL）**")
    examples_sql = [
        "一共有多少个用户？",
        "所有用户的总卡路里消耗是多少？",
        "查询用户1的跑步记录",
    ]
    for q in examples_sql:
        if st.button(q, key=f"sql_{q}"):
            st.session_state["input"] = q

    st.markdown("**知识问答（→ RAG）**")
    examples_rag = [
        "跑步后腿酸怎么办？",
        "增肌需要注意什么？",
        "如何制定训练计划？",
    ]
    for q in examples_rag:
        if st.button(q, key=f"rag_{q}"):
            st.session_state["input"] = q

    st.markdown("**综合分析（→ 组合）**")
    examples_combo = [
        "查询用户1的跑步数据并给出建议",
    ]
    for q in examples_combo:
        if st.button(q, key=f"combo_{q}"):
            st.session_state["input"] = q

# 初始化对话历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 来源"):
                for s in msg["sources"]:
                    st.code(s)
        if msg.get("route"):
            st.caption(f"路由类型：{msg['route']}")

# 输入框
query = st.chat_input("请输入你的问题...")

# 点击侧边栏示例时自动填入
if "input" in st.session_state and st.session_state["input"]:
    query = st.session_state.pop("input")

# 处理输入
if query:
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # 调用 Coordinator
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            coordinator = get_coordinator()
            result      = coordinator.run(query)

        if result.status == AgentStatus.SUCCESS:
            st.markdown(result.content)

            # 显示来源
            if result.sources:
                with st.expander("📎 来源"):
                    for s in result.sources:
                        st.code(s)

            # 保存到历史
            st.session_state.messages.append({
                "role":    "assistant",
                "content": result.content,
                "sources": result.sources,
            })

        else:
            error_msg = f"❌ 出错了：{result.error_message}"
            st.error(error_msg)
            st.session_state.messages.append({
                "role":    "assistant",
                "content": error_msg,
            })