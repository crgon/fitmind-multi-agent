# ============================================================
# test/test_coordinator.py —— Coordinator 完整测试
# ============================================================
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from unittest.mock import MagicMock
from agent.coordinator.coordinator import Coordinator
from agent.coordinator.router import RouteType
from agent.shared.models import AgentResponse, AgentStatus
from agent.shared.exceptions import AgentBaseError


# ============================================================
# 辅助函数区
# 抽出来的原因：DRY原则，避免每个测试重复写相同的构造代码
# ============================================================

def make_route_json(route_type: str, order: list = None) -> str:
    """
    构造 Router 期望格式的 JSON 字符串
    route_type: "sql_only" / "rag_only" / "sequential" / "parallel"
    """
    return json.dumps({
        "route_type": route_type,
        "reasoning":  "测试路由",
        "order":      order or ["sql"],
    }, ensure_ascii=False)


def make_success_response(content: str, sources: list = None) -> AgentResponse:
    """
    构造一个成功的 AgentResponse
    用于 mock_sql_agent.run() 和 mock_rag_agent.run() 的返回值
    """
    return AgentResponse(
        session_id = "test-session-001",
        status     = AgentStatus.SUCCESS,
        content    = content,
        sources    = sources or [],
    )


def setup_coordinator(route_json: str, sql_content: str = None,
                      rag_content: str = None, merge_content: str = None,
                      use_side_effect: bool = False):
    """
    一次性创建 Coordinator 和所有 Mock 对象
    参数说明：
      route_json      : LLM第一次调用（路由决策）返回的JSON
      sql_content     : sql_agent.run() 返回的内容
      rag_content     : rag_agent.run() 返回的内容
      merge_content   : LLM第二次调用（合并结果）返回的内容
      use_side_effect : 是否需要LLM被调用两次（SEQUENTIAL/PARALLEL需要）
    """
    mock_llm       = MagicMock()
    mock_sql_agent = MagicMock()
    mock_rag_agent = MagicMock()

    # 根据是否需要两次调用，选择 return_value 还是 side_effect
    if use_side_effect and merge_content:
        # side_effect 是列表时，按顺序返回：
        # 第1次 invoke() → route_json（路由决策）
        # 第2次 invoke() → merge_content（合并结果）
        mock_llm.invoke.side_effect = [route_json, merge_content]
    else:
        mock_llm.invoke.return_value = route_json

    # 设置 sql_agent 和 rag_agent 的返回值
    if sql_content:
        mock_sql_agent.run.return_value = make_success_response(
            content = sql_content,
            sources = ["SELECT * FROM workout_sessions"],
        )
    if rag_content:
        mock_rag_agent.run.return_value = make_success_response(
            content = rag_content,
            sources = ["fitness_guide.pdf"],
        )

    coordinator = Coordinator(
        llm       = mock_llm,
        sql_agent = mock_sql_agent,
        rag_agent = mock_rag_agent,
    )

    return coordinator, mock_llm, mock_sql_agent, mock_rag_agent


# ============================================================
# 测试1：SQL_ONLY 路径
# 验证：只调用 SQLAgent，不调用 RAGAgent，结果直接透传
# ============================================================
def test_sql_only_route():
    coordinator, mock_llm, mock_sql_agent, mock_rag_agent = setup_coordinator(
        route_json  = make_route_json("sql_only", ["sql"]),
        sql_content = "查询结果：共30名用户",
    )

    result = coordinator.run("用户总数是多少？")

    # ── 结果验证 ──────────────────────────────────────────
    assert result.status  == AgentStatus.SUCCESS
    assert result.content == "查询结果：共30名用户"
    # SQL_ONLY 直接透传 sql_agent 的结果，content 应该完全一致

    # ── 调用验证（行为验证）──────────────────────────────
    mock_sql_agent.run.assert_called_once()
    # sql_agent 必须被调用了一次

    mock_rag_agent.run.assert_not_called()
    # ⭐ 关键：SQL_ONLY 模式下，rag_agent 绝对不能被调用
    # 如果被调用了，说明路由逻辑有 bug

    print(f"✅ SQL_ONLY: sql调用={mock_sql_agent.run.call_count}次"
          f", rag调用={mock_rag_agent.run.call_count}次")
    print(f"   结果: {result.content}")


# ============================================================
# 测试2：RAG_ONLY 路径
# 验证：只调用 RAGAgent，不调用 SQLAgent
# ============================================================
def test_rag_only_route():
    coordinator, mock_llm, mock_sql_agent, mock_rag_agent = setup_coordinator(
        route_json  = make_route_json("rag_only", ["rag"]),
        rag_content = "健身原则：循序渐进、持之以恒、科学训练",
    )

    result = coordinator.run("健身训练有哪些基本原则？")

    assert result.status  == AgentStatus.SUCCESS
    assert result.content == "健身原则：循序渐进、持之以恒、科学训练"

    mock_rag_agent.run.assert_called_once()
    mock_sql_agent.run.assert_not_called()
    # ⭐ RAG_ONLY 模式下，sql_agent 不能被调用

    print(f"✅ RAG_ONLY: rag调用={mock_rag_agent.run.call_count}次"
          f", sql调用={mock_sql_agent.run.call_count}次")


# ============================================================
# 测试3：SEQUENTIAL 路径（最复杂，最重要）
# 验证：
#   1. SQL 先执行
#   2. SQL 结果被塞入 RAG 的 context
#   3. 两份结果被 LLM 合并
#   4. sources 来自两个 agent 的合并
# ============================================================
def test_sequential_route():
    SQL_CONTENT = "用户1的跑步总距离：17.2km"
    RAG_CONTENT = "跑步训练建议：每周不超过5次，注意恢复"
    MERGE_RESULT = "综合分析：你已跑了17.2km，建议注意恢复，每周不超过5次"

    coordinator, mock_llm, mock_sql_agent, mock_rag_agent = setup_coordinator(
        route_json      = make_route_json("sequential", ["sql", "rag"]),
        sql_content     = SQL_CONTENT,
        rag_content     = RAG_CONTENT,
        merge_content   = MERGE_RESULT,
        use_side_effect = True,  # LLM 被调用两次，需要 side_effect
    )

    result = coordinator.run("分析我的跑步数据并给出训练建议")

    # ── 基本结果验证 ──────────────────────────────────────
    assert result.status  == AgentStatus.SUCCESS
    assert result.content == MERGE_RESULT
    # SEQUENTIAL 最终返回的是 LLM 合并后的内容

    # ── ⭐ 核心验证：SQL结果是否传入了RAG的context ────────
    rag_call_request = mock_rag_agent.run.call_args[0][0]
    # call_args[0][0] 的含义：
    # call_args    → (args, kwargs) 元组
    # call_args[0] → 位置参数列表
    # call_args[0][0] → 第一个位置参数，即 request 对象

    assert rag_call_request.context is not None
    # RAG 收到的 request 必须有 context

    assert SQL_CONTENT in rag_call_request.context[0]["content"]
    # ⭐ SQL 的查询结果必须出现在 RAG 的 context 里
    # 这是 SEQUENTIAL 的核心逻辑：后者依赖前者的结果
    # 如果这个断言失败，说明 _run_sequential 没有正确传递结果

    # ── sources 合并验证 ──────────────────────────────────
    assert len(result.sources) == 2
    # sql 的 sources（1条）+ rag 的 sources（1条）= 2条
    # 来源引用必须完整保留，用于溯源

    # ── LLM 调用次数验证 ──────────────────────────────────
    assert mock_llm.invoke.call_count == 2
    # 第1次：router.decide() 做路由
    # 第2次：_merge() 合并结果
    # 如果只调用了1次，说明 merge 没有执行

    print(f"✅ SEQUENTIAL: LLM调用={mock_llm.invoke.call_count}次")
    print(f"   SQL结果传入RAG context: ✅")
    print(f"   合并sources数量: {len(result.sources)}")
    print(f"   最终回答: {result.content}")


# ============================================================
# 测试4：PARALLEL 路径
# 验证：两个 Agent 都被调用，结果合并
# ============================================================
def test_parallel_route():
    coordinator, mock_llm, mock_sql_agent, mock_rag_agent = setup_coordinator(
        route_json      = make_route_json("parallel", ["sql", "rag"]),
        sql_content     = "本月运动数据：跑步5次，骑行3次",
        rag_content     = "本月运动建议：保持现有频率，增加拉伸",
        merge_content   = "综合：本月运动表现良好，建议增加拉伸",
        use_side_effect = True,
    )

    result = coordinator.run("给我本月的运动总结和建议")

    assert result.status == AgentStatus.SUCCESS

    # PARALLEL 两个 agent 都必须被调用
    mock_sql_agent.run.assert_called_once()
    mock_rag_agent.run.assert_called_once()

    # PARALLEL 的 RAG 不应该有 SQL 的 context（两者独立）
    rag_call_request = mock_rag_agent.run.call_args[0][0]
    assert rag_call_request.context is None or rag_call_request.context == []
    # ⭐ 和 SEQUENTIAL 的关键区别：
    # SEQUENTIAL：rag_request.context = [sql结果]  有依赖
    # PARALLEL：  rag_request.context = None        无依赖

    assert len(result.sources) == 2
    print(f"✅ PARALLEL: sql和rag都调用了，结果独立合并")


# ============================================================
# 测试5：异常处理
# 验证：Agent 抛异常时，Coordinator 正确捕获，不崩溃
# ============================================================
def test_coordinator_handles_agent_error():
    mock_llm       = MagicMock()
    mock_sql_agent = MagicMock()
    mock_rag_agent = MagicMock()

    mock_llm.invoke.return_value = make_route_json("sql_only", ["sql"])

    # 模拟 sql_agent 抛出业务异常
    mock_sql_agent.run.side_effect = AgentBaseError("数据库连接超时")
    # side_effect 是异常类或实例时：调用时直接抛出该异常

    coordinator = Coordinator(
        llm=mock_llm, sql_agent=mock_sql_agent, rag_agent=mock_rag_agent
    )
    result = coordinator.run("查询用户数量")

    # Coordinator 必须捕获异常，返回 ERROR 状态
    assert result.status     == AgentStatus.ERROR
    assert result.error_code == "COORDINATOR_ERROR"
    assert "数据库连接超时"  in result.error_message
    # 错误信息要透传，方便排查

    print(f"✅ 异常被正确捕获: {result.error_message}")
    print(f"   状态: {result.status}, 错误码: {result.error_code}")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  开始测试 Coordinator")
    print("=" * 50)

    tests = [
        ("SQL_ONLY路径",    test_sql_only_route),
        ("RAG_ONLY路径",    test_rag_only_route),
        ("SEQUENTIAL路径",  test_sequential_route),
        ("PARALLEL路径",    test_parallel_route),
        ("异常处理",        test_coordinator_handles_agent_error),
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
        print("  🎉 Coordinator 全部测试通过！")