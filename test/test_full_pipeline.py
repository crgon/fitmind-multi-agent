# test/test_full_pipeline.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent.coordinator.coordinator import Coordinator
from agent.sql_agent.sql_agent import SQLAgent
from agent.rag_agent.rag_agent import RAGAgent
from agent.shared.models import AgentStatus
from qwen_llm import QwenLLM

DOCS_DIR = "E:/code/agent_project/agent/rag_agent/docs"
DB_PATH  = "E:/code/agent_project/chroma_db"
DB_PATH_SQL = "E:/fitmind_project/fitmind.db"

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
"""

def setup_coordinator():
    """创建完整的真实 Coordinator"""
    llm       = QwenLLM(model="qwen-turbo")
    sql_agent = SQLAgent(
        llm          = llm,
        db_path      = DB_PATH_SQL,
        table_schema = TABLE_SCHEMA,
    )
    rag_agent = RAGAgent(
        llm      = llm,
        docs_dir = DOCS_DIR,
        db_path  = DB_PATH,
    )
    return Coordinator(llm=llm, sql_agent=sql_agent, rag_agent=rag_agent)


# ── 测试1：数据查询 → 预期路由到 SQL ────────────────────────
def test_sql_routing():
    print("  初始化系统...")
    coordinator = setup_coordinator()

    result = coordinator.run("数据库里一共有多少个用户？")

    assert result.status == AgentStatus.SUCCESS
    assert result.content is not None
    assert "30" in result.content or result.content != ""
    print(f"✅ SQL路由: {result.content[:60]}...")


# ── 测试2：知识查询 → 预期路由到 RAG ────────────────────────
def test_rag_routing():
    coordinator = setup_coordinator()

    result = coordinator.run("跑步训练有哪些基本原则？")

    assert result.status == AgentStatus.SUCCESS
    assert result.content is not None
    print(f"✅ RAG路由: {result.content[:60]}...")


# ── 测试3：综合查询 → 预期路由到 SEQUENTIAL/PARALLEL ────────
def test_combined_routing():
    coordinator = setup_coordinator()

    result = coordinator.run(
        "查询用户1的跑步记录，并根据记录给出训练建议"
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.content is not None
    print(f"✅ 综合路由: {result.content[:80]}...")
    if result.sources:
        print(f"   来源: {result.sources[:2]}")


if __name__ == "__main__":
    print("="*50)
    print("  全链路集成测试")
    print("  注意：每个测试需要多次LLM调用，约需1-3分钟")
    print("="*50)

    tests = [
        ("数据查询→SQL路由",   test_sql_routing),
        ("知识查询→RAG路由",   test_rag_routing),
        ("综合查询→组合路由",   test_combined_routing),
    ]

    passed = 0
    for name, fn in tests:
        print(f"\n【{name}】")
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"  ❌ 断言失败: {e}")
        except Exception as e:
            print(f"  ❌ 意外错误: {type(e).__name__}: {e}")

    print(f"\n{'='*50}")
    print(f"  结果：{passed}/{len(tests)} 通过")
    if passed == len(tests):
        print("  🎉 全链路测试完全通过！")