# ============================================================
# sql_agent/sql_executor.py —— SQL执行器
# ============================================================
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Optional, List, Dict


# ── 执行结果数据类 ────────────────────────────────────────────
@dataclass
class SQLExecutionResult:
    success:    bool                      # 是否执行成功
    rows_count: int                       # 返回行数
    data:       Optional[List[Dict]]      # 查询结果，每行是一个 dict
    error:      Optional[str] = None      # 错误信息，成功时为 None

    # ── 设计说明 ──────────────────────────────────────────
    # 查询成功但结果为空：success=True,  rows_count=0, data=[]
    # 查询执行出错：      success=False, rows_count=0, data=None
    #
    # 为什么 data=[] 和 data=None 要区分？
    # data=[]   → SQL执行成功，只是没有符合条件的数据
    #             上层告诉用户："没有找到相关数据"
    # data=None → SQL本身有问题，根本没有执行成功
    #             上层记录错误日志，考虑重试或报错


class SQLExecutor:

    def __init__(self, db_path: str):
        # db_path：SQLite 数据库文件的路径
        # 例："/data/app.db" 或 ":memory:"（内存数据库，测试用）
        self.db_path = db_path
        self.logger  = logging.getLogger(self.__class__.__name__)

    # ──────────────────────────────────────────────────────
    # 核心方法：执行 SQL，返回结构化结果
    # ──────────────────────────────────────────────────────
    def execute(self, sql: str) -> SQLExecutionResult:
        self.logger.info(f"开始执行SQL: {sql[:60]}...")

        try:
            # ✅ 用 with 语句管理连接
            # 无论是否抛出异常，退出 with 块时连接自动关闭
            # 不用手动 conn.close()，彻底避免连接泄漏
            #
            # 对比不用 with 的风险：
            # conn = sqlite3.connect(...)
            # cursor.execute(sql)   ← 如果这里抛异常
            # conn.close()          ← 这行永远不会执行！连接泄漏！
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # 执行 SQL 语句
                cursor.execute(sql)

                # 获取所有结果行（列表，每行是一个元组）
                # 例：[("张三", 25), ("李四", 30)]
                rows = cursor.fetchall()

                # 获取列名列表
                # cursor.description 是元组列表，每个元组第一个元素是列名
                # 例：[("name", ...), ("age", ...)]
                # 用列表推导式取出第一个元素
                columns = [desc[0] for desc in cursor.description]

                # 把结果转成 List[Dict] 格式，更易读
                # zip(columns, row) 把列名和值配对
                # dict(...) 转成字典
                # 例：zip(["name","age"], ("张三",25))
                #   → {"name": "张三", "age": 25}
                results = [dict(zip(columns, row)) for row in rows]

            # 记录执行结果
            self.logger.info(f"SQL执行成功，返回 {len(rows)} 行数据")

            # 返回成功结果
            # 注意：results 可能是 []（空列表），这是正常的
            return SQLExecutionResult(
                success    = True,
                rows_count = len(rows),
                data       = results,   # 空列表 [] 也是有效的 data
                error      = None,
            )

        except sqlite3.OperationalError as e:
            # SQL 语法错误、表不存在、列名不存在等
            # 这类错误说明 SQL 本身有问题，通常不值得重试
            self.logger.error(f"SQL语法或结构错误: {str(e)}")
            return SQLExecutionResult(
                success    = False,
                rows_count = 0,
                data       = None,    # None 表示压根没拿到结果
                error      = f"SQL执行错误: {str(e)}",
            )

        except sqlite3.DatabaseError as e:
            # 数据库文件损坏、磁盘问题等底层错误
            # 比 OperationalError 更严重，需要告警
            self.logger.error(f"数据库底层错误: {str(e)}")
            return SQLExecutionResult(
                success    = False,
                rows_count = 0,
                data       = None,
                error      = f"数据库错误: {str(e)}",
            )

        except Exception as e:
            # 兜底：捕获所有未预料到的异常
            # 生产系统里这里通常还会触发告警通知
            self.logger.error(f"未知错误: {str(e)}")
            return SQLExecutionResult(
                success    = False,
                rows_count = 0,
                data       = None,
                error      = f"未知错误: {str(e)}",
            )