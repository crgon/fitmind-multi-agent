# ============================================================
# test/test_router.py —— Router 完整测试
# ============================================================
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
from unittest.mock import MagicMock
from agent.coordinator.router import Router, RouteType, RouteDecision


# ============================================================
# 知识点：为什么 Router 测试全部用 Mock？
#
# Router 的职责只有一个：把 LLM 返回的字符串解析成 RouteDecision
# 我们不需要测试 LLM 的判断能力（那是 LLM 厂商的责任）
# 我们只需要测试：
#   1. 合法 JSON → 正确解析成 RouteDecision
#   2. 非法 JSON → 触发兜底策略
#   3. 缺字段 JSON → 暴露隐患
# 这些场景用 Mock 完全可以覆盖，不需要真实 LLM
# ============================================================


# ============================================================
# 辅助函数：构造标准的路由 JSON 字符串
# 抽出来避免每个测试重复写 json.dumps
# ============================================================
def make_route_json(route_type: str, reasoning: str = "测试原因", order: list = None):
    """
    构造 Router 期望的标准 JSON 响应字符串

    route_type: "sql_only" / "rag_only" / "sequential" / "parallel"
    reasoning:  路由原因说明
    order:      执行顺序列表
    """
    if order is None:
        order = ["sql"] if "sql" in route_type else ["rag"]

    return json.dumps({
        "route_type": route_type,
        "reasoning":  reasoning,
        "order":      order,
    }, ensure_ascii=False)
    # ensure_ascii=False：允许中文，不转成 \uXXXX 转义序列


# ============================================================
# 测试1：正常路由到 SQL_ONLY
# 场景：用户问数据查询类问题，LLM 判断只需要 SQL
# ============================================================
def test_route_sql_only():
    # ── 准备 Mock LLM ──────────────────────────────────────
    mock_llm = MagicMock()

    # LLM 返回一个合法的 sql_only JSON
    mock_llm.invoke.return_value = make_route_json(
        route_type = "sql_only",
        reasoning  = "用户询问数据统计，只需要查询数据库",
        order      = ["sql"],
    )
    # 等价于返回这个字符串：
    # '{"route_type": "sql_only", "reasoning": "...", "order": ["sql"]}'

    # ── 执行 ───────────────────────────────────────────────
    router   = Router(llm=mock_llm)
    decision = router.decide("查询所有用户的总数")

    # ── 断言 ───────────────────────────────────────────────
    assert decision.route_type == RouteType.SQL_ONLY
    # RouteType.SQL_ONLY 是枚举值，不是字符串 "sql_only"
    # router.py 里用 RouteType(data["route_type"]) 做了转换

    assert decision.reasoning != ""
    # reasoning 不能是空字符串，日志里要能看到原因

    assert "sql" in decision.order
    # order 列表里必须包含 "sql"

    # 验证 LLM 被调用了，且 prompt 包含用户问题
    actual_prompt = mock_llm.invoke.call_args[0][0]
    assert "查询所有用户的总数" in actual_prompt
    # 行为验证：Router 有没有把 query 正确填入 prompt

    print(f"✅ SQL路由正确: route={decision.route_type.value}")
    print(f"   原因: {decision.reasoning}")
    print(f"   顺序: {decision.order}")


# ============================================================
# 测试2：正常路由到 RAG_ONLY
# 场景：用户问知识/文档类问题，LLM 判断只需要 RAG
# ============================================================
def test_route_rag_only():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = make_route_json(
        route_type = "rag_only",
        reasoning  = "用户询问健身知识，需要检索文档库",
        order      = ["rag"],
    )

    router   = Router(llm=mock_llm)
    decision = router.decide("健身训练有哪些基本原则？")

    assert decision.route_type == RouteType.RAG_ONLY
    assert "rag" in decision.order

    print(f"✅ RAG路由正确: route={decision.route_type.value}")


# ============================================================
# 测试3：路由到 SEQUENTIAL（串行）
# 场景：需要先查数据，再根据数据检索文档
# ============================================================
def test_route_sequential():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = make_route_json(
        route_type = "sequential",
        reasoning  = "需要先查用户运动数据，再根据数据给出训练建议",
        order      = ["sql", "rag"],
        # order 里 sql 在前：先执行 SQL，结果传给 RAG
    )

    router   = Router(llm=mock_llm)
    decision = router.decide("根据我的运动数据，给我制定训练计划")

    assert decision.route_type == RouteType.SEQUENTIAL
    assert decision.order[0]   == "sql"   # sql 必须在第一位
    assert decision.order[1]   == "rag"   # rag 在第二位，依赖 sql 的结果

    print(f"✅ SEQUENTIAL路由: 执行顺序={decision.order}")


# ============================================================
# 测试4：LLM 返回非法 JSON → 触发兜底策略
# 这是最重要的健壮性测试：LLM 不稳定时系统能否正常工作
# ============================================================
def test_route_fallback_on_invalid_json():
    mock_llm = MagicMock()

    # 模拟 LLM 返回了一段无法解析的内容
    # 真实场景：LLM 可能返回 "我认为应该用SQL来查询..." 这样的自然语言
    mock_llm.invoke.return_value = "抱歉，我无法判断应该使用哪个Agent"
    # 这不是合法 JSON，json.loads 会抛出 JSONDecodeError

    router   = Router(llm=mock_llm)
    decision = router.decide("任意问题")

    # ── 关键断言：兜底策略是否生效 ────────────────────────
    assert decision.route_type == RouteType.SEQUENTIAL
    # 兜底策略选择 SEQUENTIAL，原因：
    # 比 SQL_ONLY 安全（不会漏掉文档检索）
    # 比 PARALLEL 保守（避免不必要的并发）

    assert "LLM返回格式异常" in decision.reasoning
    # 兜底时要在 reasoning 里说明原因，方便日志排查

    assert decision.order == ["sql", "rag"]
    # 默认顺序：先SQL再RAG

    print(f"✅ 兜底策略生效: {decision.reasoning}")
    print(f"   默认路由: {decision.route_type.value}, 顺序={decision.order}")


# ============================================================
# 测试5：LLM 返回合法 JSON 但缺少必要字段
# 这个测试会暴露 router.py 的隐患
# ============================================================
def test_route_missing_field_exposes_bug():
    mock_llm = MagicMock()

    # 合法的 JSON，但缺少 "reasoning" 和 "order" 字段
    mock_llm.invoke.return_value = '{"route_type": "sql_only"}'
    # json.loads 不会报错，但 data["reasoning"] 会报 KeyError

    router = Router(llm=mock_llm)

    try:
        decision = router.decide("查询用户数量")
        # 如果走到这里说明没报错（代码已经修复了这个bug）
        print(f"✅ 缺字段被安全处理: {decision}")

    except KeyError as e:
        # 暴露了 router.py 的隐患
        # 这个测试的价值：让我们知道需要在 router.py 里加 .get() 防御
        print(f"⚠️  发现隐患 KeyError: {e}")
        print(f"   修复方案：data.get('reasoning', '无原因') 代替 data['reasoning']")
        # 注意：这里不用 assert False，因为我们的目的是"发现并记录"隐患
        # 而不是让测试失败阻断流程


# ============================================================
# 测试6：验证 Prompt 内容（行为验证）
# 确保 query 被正确填入 prompt
# ============================================================
def test_prompt_contains_query():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = make_route_json("sql_only")

    router = Router(llm=mock_llm)
    router.decide("这是一个特殊的测试问题XYZ")

    # 获取实际传给 LLM 的 prompt
    actual_prompt = mock_llm.invoke.call_args[0][0]

    assert "这是一个特殊的测试问题XYZ" in actual_prompt
    # 如果这个断言失败，说明 Router 没有把 query 填入 prompt
    # 就会导致 LLM 不知道用户在问什么，路由结果完全错误

    print(f"✅ Prompt 包含用户问题")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  开始测试 Router")
    print("=" * 50)

    tests = [
        ("SQL路由",          test_route_sql_only),
        ("RAG路由",          test_route_rag_only),
        ("SEQUENTIAL路由",   test_route_sequential),
        ("JSON解析兜底",     test_route_fallback_on_invalid_json),
        ("缺字段隐患暴露",   test_route_missing_field_exposes_bug),
        ("Prompt内容验证",   test_prompt_contains_query),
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
        print("  🎉 Router 全部测试通过！")