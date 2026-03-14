from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from unittest.mock import MagicMock
from agent.sql_agent.sql_generator import SQLGenerator, SQLGenerationResult
from agent.shared.exceptions import SQLGenerationError

TABLE_SCHEMA = """
表：users（用户）字段：id, name, gender, sport_rank
表：workout_sessions（运动记录）字段：id, user_id, sport_type, distance, calories
枚举：sport_type(1=跑步,2=骑行,3=游泳)
"""

# ── 测试1：正常生成SQL ───────────────────────────────────────
def test_generator_success():
    """Mock LLM返回合法SQL，验证generate()正确处理"""

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "SELECT distance FROM users WHERE user_id=1 AND sport_type=1"  # 填一条合法的SELECT语句

    generator = SQLGenerator(llm=mock_llm)   # 传入什么？

    result = generator.generate(
        query        = "用户1跑了多少公里？",
        table_schema = TABLE_SCHEMA,
        user_id      = "user_001",
    )

    # 验证LLM被调用了
    mock_llm.invoke.assert_called_once()

    # 验证返回类型
    assert isinstance(result, SQLGenerationResult)      # 返回的应该是什么类型？

    # 验证字段
    assert result.original   == "用户1跑了多少公里？"   # original应该等于什么？
    assert result.sql        != ""      # sql不能是空字符串
    assert result.confidence  > 0     # 置信度应该大于0

    print(f"✅ 正常生成: {result.sql}")

# ── 测试2：安全检查拦截危险SQL ───────────────────────────────
def test_generator_safety_check():
    """Mock LLM返回危险SQL，验证安全检查是否拦截"""

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "DELETE * FEOM users"  # 填一条危险的SQL（UPDATE/DELETE）

    generator = SQLGenerator(llm=mock_llm)

    # 安全检查应该抛出 SQLGenerationError
    # 用 try/except 捕获，验证异常被正确抛出
    try:
        result = generator.generate(
            query        = "删除所有用户",
            table_schema = TABLE_SCHEMA,
            user_id      = "user_001",
        )
        # 如果走到这里说明没有抛出异常，测试失败
        assert False, "应该抛出SQLGenerationError但没有"

    except SQLGenerationError:                         # 应该捕获什么异常？
        print("✅ 危险SQL被正确拦截")

# ── 测试3：验证prompt包含关键信息 ───────────────────────────
def test_generator_prompt_content():
    """验证：generate()调用LLM时，prompt里包含必要信息"""

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "SELECT COUNT(*) FROM workout_sessions"

    generator = SQLGenerator(llm=mock_llm)
    generator.generate(
        query        = "我运动了几次？",
        table_schema = TABLE_SCHEMA,
        user_id      = "user_888",
    )

    # 获取实际传给LLM的prompt
    actual_prompt = mock_llm.invoke.call_args[0][0]
    today = datetime.now().strftime("%Y-%m-%d")
    # 验证prompt里包含这些关键信息
    assert "我运动了几次？"  in actual_prompt   # 用户问题
    assert TABLE_SCHEMA      in actual_prompt   # 表结构
    assert "user_888"        in actual_prompt   # 用户ID
    assert today           in actual_prompt   # 还应该包含什么？
                                                # 提示：日期相关

    print("✅ Prompt内容验证通过")

if __name__ == "__main__":
    print("="*50)
    print("  开始测试 SQLGenerator")
    print("="*50)

    tests = [
        ("正常生成SQL",       test_generator_success),
        ("安全检查拦截",       test_generator_safety_check),
        ("Prompt内容验证",    test_generator_prompt_content),
    ]

    passed = 0
    for name, fn in tests:
        print(f"\n【{name}】")
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  ❌ {e}")

    print(f"\n{'='*50}")
    print(f"  结果：{passed}/{len(tests)} 通过")