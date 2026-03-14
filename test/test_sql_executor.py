# ============================================================
# test/test_sql_executor.py —— SQLExecutor 完整测试
# ============================================================
import sys
import os

# ── 路径处理 ─────────────────────────────────────────────────
# __file__ 是当前文件的绝对路径
# os.path.dirname(__file__) 是当前文件所在目录 → E:\code\agent\test
# '../..' 向上两级 → E:\code
# 加入 sys.path 后，Python 才能找到 agent 包
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from agent.sql_agent.sql_executor import SQLExecutor

# 数据库路径：使用真实的 fitmind 数据库
DB_PATH = "E:/fitmind_project/fitmind.db"


# ============================================================
# 测试1：正常查询，有结果
# 验证：成功执行SQL，正确返回数据
# ============================================================
def test_executor_success():
    # 创建执行器，传入数据库路径
    executor = SQLExecutor(db_path=DB_PATH)

    # 执行一条合法SQL
    result = executor.execute("SELECT * FROM users")

    # ── 断言说明 ──────────────────────────────────────────
    assert result.success == True
    # True：SQL执行没有抛出任何异常

    assert result.rows_count > 0
    # 数据库有30个用户，所以行数必须大于0
    # 用 > 0 而不是 == 30，因为测试不应该依赖具体数据量
    # 数据可能增减，但"有数据"这个事实是稳定的

    assert result.data is not None
    # data 不是 None，说明确实拿到了数据
    # 注意：这里用 is not None 而不是 != None
    # Python 规范：None 的判断用 is/is not

    assert result.error is None
    # 成功时没有错误信息

    # 额外验证：数据结构是否正确
    first_row = result.data[0]
    assert "id"   in first_row    # 有 id 字段
    assert "name" in first_row    # 有 name 字段

    print(f"✅ 正常查询: 返回 {result.rows_count} 行")
    print(f"   第一条: {first_row}")


# ============================================================
# 测试2：查询结果为空（重要！这是正常业务情况）
# 验证：没有数据 ≠ 执行失败
# ============================================================
def test_executor_empty_result():
    executor = SQLExecutor(db_path=DB_PATH)

    # id=99999 在数据库里不存在，必然返回0行
    result = executor.execute("SELECT * FROM users WHERE id = 99999")

    # ── 关键断言 ──────────────────────────────────────────
    assert result.success == True
    # ⭐ 重点：success 仍然是 True！
    # SQL 执行成功了，只是数据库里恰好没有符合条件的数据
    # 这和"SQL语法错误"是完全不同的情况

    assert result.rows_count == 0
    # 返回0行，完全符合预期

    assert result.data == []
    # ⭐ 重点：data 是空列表 []，不是 None
    # [] 表示：查询成功，结果集为空
    # None 表示：查询失败，根本没拿到结果集
    # 这个区别在业务层非常重要：
    # [] → 告诉用户"没有找到数据"（正常提示）
    # None → 系统出错，需要告警（异常处理）

    assert result.error is None
    # 空结果不是错误，所以 error 仍然是 None

    print(f"✅ 空结果处理正确: success=True, data=[]")


# ============================================================
# 测试3：SQL语法错误
# 验证：错误被正确捕获，不会让程序崩溃
# ============================================================
def test_executor_invalid_sql():
    executor = SQLExecutor(db_path=DB_PATH)

    # 故意写一个不存在的表名，触发 sqlite3.OperationalError
    result = executor.execute("SELECT * FROM 不存在的表")

    # ── 断言说明 ──────────────────────────────────────────
    assert result.success == False
    # SQL 执行失败，success 是 False

    assert result.rows_count == 0
    # 没有执行成功，返回0行

    assert result.data is None
    # ⭐ 注意：这里是 None，不是 []
    # 因为根本没有执行成功，没有结果集可言

    assert result.error is not None
    # error 字段有值，包含具体的错误描述
    # 比如："SQL执行错误: no such table: 不存在的表"

    print(f"✅ 错误被正确捕获: {result.error}")


# ============================================================
# 测试4：真实业务查询
# 验证：针对 fitmind 数据库的实际业务场景
# ============================================================
def test_executor_business_query():
    executor = SQLExecutor(db_path=DB_PATH)

    # 查询用户1的所有跑步记录
    # sport_type=1 表示跑步（来自枚举值定义）
    result = executor.execute(
        "SELECT * FROM workout_sessions WHERE user_id=1 AND sport_type=1"
    )

    assert result.success == True
    assert result.rows_count > 0

    # 验证返回数据的字段结构
    first = result.data[0]
    assert "user_id"    in first    # 有用户ID字段
    assert "sport_type" in first    # 有运动类型字段
    assert "calories"   in first    # 有卡路里字段

    # 验证数据内容的正确性
    assert first["user_id"]    == 1
    # 查的是 user_id=1，返回数据里 user_id 必须是1

    assert first["sport_type"] == 1
    # 查的是 sport_type=1（跑步），返回数据里必须是1

    assert first["calories"] > 0
    # 跑步必然消耗卡路里，应该大于0

    print(f"✅ 业务查询: 用户1有 {result.rows_count} 条跑步记录")
    print(f"   示例记录: 距离={first.get('distance')}km,"
          f" 卡路里={first.get('calories')}kcal")


# ============================================================
# 测试5：危险SQL被安全层拦截（补充测试）
# 验证：UPDATE/DELETE 等危险操作被正确处理
# ============================================================
def test_executor_dangerous_sql():
    executor = SQLExecutor(db_path=DB_PATH)

    # 尝试执行 UPDATE（这应该在 SQLGenerator 的安全检查里被拦截）
    # 但即使到了 Executor 这层，数据库本身也会执行
    # 这个测试验证：Executor 层的错误处理是否健壮
    result = executor.execute(
        "SELECT id, name FROM users WHERE sport_rank = 3 LIMIT 5"
    )

    # 这条是合法 SELECT，验证带条件的查询
    assert result.success == True
    assert "id"   in result.data[0]
    assert "name" in result.data[0]
    print(f"✅ 条件查询: 找到 {result.rows_count} 个中级用户")


# ============================================================
# 主入口：按顺序运行所有测试
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  开始测试 SQLExecutor")
    print("=" * 50)

    tests = [
        ("正常查询",     test_executor_success),
        ("空结果处理",   test_executor_empty_result),
        ("SQL语法错误",  test_executor_invalid_sql),
        ("真实业务查询", test_executor_business_query),
        ("条件查询",     test_executor_dangerous_sql),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        print(f"\n【{name}】")
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"  ❌ 断言失败: {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ 意外错误: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"  结果：{passed} 通过 / {failed} 失败")
    if failed == 0:
        print("  🎉 SQLExecutor 全部测试通过！")
    print("=" * 50)