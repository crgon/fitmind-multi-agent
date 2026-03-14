# test/test_sql_agent_integration.py
import sys, os

from qwen_llm import QwenLLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent.sql_agent.sql_agent import SQLAgent
from agent.shared.models import AgentRequest, AgentStatus
from ollama_llm import OllamaLLM

DB_PATH = "E:/fitmind_project/fitmind.db"

TABLE_SCHEMA = """
表：users（用户信息）
- id: INTEGER 主键
- name: TEXT 姓名
- gender: INTEGER 性别(0=女,1=男)
- birthday: TEXT 生日
- weight: REAL 体重(kg)
- height: REAL 身高(m)
- sport_rank: INTEGER 运动等级(1=新手到5=专家)
- fitness_goal: INTEGER 训练目标(1=减脂,2=增肌,3=耐力提升)

表：workout_sessions（运动记录）
- id: INTEGER 主键
- user_id: INTEGER 用户ID
- sport_type: INTEGER 运动类型(1=跑步,2=骑行,3=游泳,4=力量训练)
- begin_time: TEXT 开始时间
- end_time: TEXT 结束时间
- distance: REAL 距离(km)
- feeling: INTEGER 运动感受(1=轻松到5=非常费力)
- calories: REAL 消耗卡路里
- heart_rate_max: INTEGER 最高心率
- heart_rate_min: INTEGER 最低心率
"""

def setup_agent():
    """创建测试用的 SQLAgent，抽出来避免重复"""
    llm = QwenLLM()          # 用什么模型？
    return SQLAgent(
        llm          = llm,             # 传入什么？
        db_path      = DB_PATH,             # 数据库在哪？
        table_schema = TABLE_SCHEMA,             # 传入什么？
    )

# ── 测试1：简单计数查询 ──────────────────────────────────────
def test_count_users():
    """查询用户总数，预期返回30"""
    agent  = setup_agent()
    result = agent.run(AgentRequest(task="用户的总数是多少？"))  # 问用户总数

    assert result.status == AgentStatus.SUCCESS                 # 应该成功
    assert result.content is not None            # 有内容
    assert result.sources is not None            # 有来源（SQL语句）
    assert "30" in result.content                          # 结果里包含数字30
    print(f"✅ 用户总数查询: {result.content}")
    print(f"   执行的SQL: {result.sources[0]}")

# ── 测试2：条件查询 ──────────────────────────────────────────
def test_query_running_sessions():
    """查询跑步记录数量"""
    agent  = setup_agent()
    result = agent.run(AgentRequest(task="查询我的跑步记录", user_id = "1" ))

    assert result.status  == AgentStatus.SUCCESS
    assert result.content is not None
    # 验证SQL里包含正确的条件
    assert "sport_type" in result.sources[0] or \
           "workout"    in result.sources[0].lower()
    print(f"✅ 跑步记录查询: {result.content}")

# ── 测试3：聚合查询 ──────────────────────────────────────────
def test_aggregate_calories():
    """查询所有用户总消耗卡路里"""
    agent  = setup_agent()
    result = agent.run(AgentRequest(task="所有用户的卡路里是多少？"))  # 问总卡路里消耗

    assert result.status == AgentStatus.SUCCESS
    assert result.content is not None
    print(f"✅ 卡路里统计: {result.content}")

# ── 测试4：空结果处理 ────────────────────────────────────────
def test_empty_result():
    """查询不存在的数据，验证空结果处理"""
    agent  = setup_agent()
    result = agent.run(
        AgentRequest(task="查询user_id为99999的运动记录")
    )

    # 空结果也是成功，不是错误
    assert result.status == AgentStatus.SUCCESS
    print(f"✅ 空结果处理: {result.content}")

if __name__ == "__main__":
    print("="*50)
    print("  SQLAgent 集成测试（真实Ollama）")
    print("  注意：每个测试需要调用LLM，约需30-60秒")
    print("="*50)

    tests = [
        ("用户总数查询", test_count_users),
        ("跑步记录查询", test_query_running_sessions),
        ("卡路里统计",   test_aggregate_calories),
        ("空结果处理",   test_empty_result),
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
            print(f"  ❌ 意外错误: {e}")

    print(f"\n{'='*50}")
    print(f"  结果：{passed}/{len(tests)} 通过")