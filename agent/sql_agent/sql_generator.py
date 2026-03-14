# ============================================================
# sql_agent/sql_generator.py —— 自然语言 → SQL
# ============================================================
import logging
from dataclasses import dataclass
from datetime import datetime
import sqlparse


# 从共享异常模块导入 SQL 专属错误
from ..shared.exceptions import SQLGenerationError


# ── 生成结果数据类 ────────────────────────────────────────────
@dataclass
class SQLGenerationResult:
    original:    str    # 用户的原始自然语言问题
    sql:         str    # 生成的 SQL 语句
    confidence:  float  # 置信度 0~1（暂时固定0.95，后续可接模型概率）


# ── 安全检查：禁止的 SQL 关键词 ──────────────────────────────
# 写成模块级常量，方便统一维护
DANGEROUS_KEYWORDS = [
    "UPDATE", "DELETE", "INSERT",
    "DROP",   "ALTER",  "TRUNCATE"
]


class SQLGenerator:

    def __init__(self, llm):
        # llm 从外部注入，不在内部创建
        self.llm    = llm
        self.logger = logging.getLogger(self.__class__.__name__)

        # Prompt 模板
        # {query}        : 用户的自然语言问题（运行时填入）
        # {table_schema} : 数据库表结构描述（运行时填入）
        # {user_id}      : 当前用户ID（运行时填入）
        # {current_date} : 当前日期（运行时填入）

        self._prompt_template = """
你是一个专业的数据库专家，擅长将自然语言转换为准确、安全的 SQL 查询。

# 数据库结构
{table_schema}

# 当前上下文
- {user_id_instruction}
- 当前日期：{current_date}
- 时间定义：
  · "今天"       = date('now')
  · "昨天"       = date('now', '-1 day')
  · "最近7天"    = date('now', '-7 days') 至今
  · "本月"       = 本月1号至今

# 查询示例
示例1：用户问"查询用户1今天跑了多少公里？"
SQL: SELECT COALESCE(SUM(distance), 0) FROM workout_sessions WHERE user_id=1 AND sport_type=1

示例2：用户问"一共有多少个用户？"
SQL: SELECT COUNT(*) FROM users

# 用户问题
"{query}"

# 输出要求（严格遵守）
1. 只返回一行 SQL，不要换行
2. 不要加分号
3. 不要任何注释或解释
4. 只允许 SELECT 查询
5. 只在涉及特定用户时才加 WHERE
6. 使用 COALESCE 处理可能的 NULL 值

SQL:
"""

    # ──────────────────────────────────────────────────────
    # 核心方法：自然语言 → SQL
    # 参数：
    #   query        : 用户的自然语言问题
    #   table_schema : 数据库表结构（调用方传入，灵活适配不同数据库）
    #   user_id      : 当前用户ID（每个用户不同，由上层业务传入）
    # ──────────────────────────────────────────────────────
    def generate(
        self,
        query:        str,
        table_schema: str,
        user_id:      str,
    ) -> SQLGenerationResult:

        self.logger.info(f"开始生成SQL, user_id={user_id}, query={query[:30]}...")

        # 第一步：获取当前日期（在方法内部获取，保证每次调用都是实时的）
        current_date = datetime.now().strftime("%Y-%m-%d")
        # strftime 格式说明：
        # %Y = 四位年份（2024）
        # %m = 两位月份（03）
        # %d = 两位日期（07）
        # ── 新增：根据 user_id 是否有效，生成不同的约束 ──
        if user_id and user_id != "unknown":
            user_id_instruction = f"当前用户ID：{user_id}，查询个人数据时用 WHERE user_id={user_id} 过滤"
        else:
            user_id_instruction = "这是全局统计查询，不需要 WHERE user_id 条件"
        # 第二步：填充 prompt 模板
        prompt = self._prompt_template.format(
            query        = query,
            table_schema = table_schema,
            user_id_instruction      = user_id_instruction,
            current_date = current_date,
        )

        # 第三步：调用 LLM 生成 SQL
        raw_sql = self.llm.invoke(prompt)

        # 第四步：清洗结果
        # strip()    : 去掉首尾空格和换行
        # 去掉分号  : 统一格式，避免部分数据库驱动报错
        sql = raw_sql.strip()

        # 第五步：安全检查
        # 必须在这里拦截，不能让危险 SQL 流到执行环节
        self._parse_check(sql)
        self._safety_check(sql)

        self.logger.info(f"SQL生成成功: {sql[:50]}...")

        # 第六步：返回结果
        return SQLGenerationResult(
            original   = query,
            sql        = sql,
            confidence = 0.95,
        )

    # ──────────────────────────────────────────────────────
    # 安全检查：拦截危险 SQL 关键词
    # 放在私有方法里，职责清晰，方便单独测试
    # ──────────────────────────────────────────────────────
    def _safety_check(self, sql: str) -> None:
        # 转大写再检查：防止 update / Update / UPDATE 绕过黑名单
        sql_upper = sql.upper()

        for keyword in DANGEROUS_KEYWORDS:
            if keyword in sql_upper:
                self.logger.error(f"安全检查失败：SQL包含禁止关键词 {keyword}")
                # 抛出自定义异常，由上层 SQLAgent 捕获处理
                raise SQLGenerationError(
                    f"生成了不安全的SQL，包含禁止关键词: {keyword}"
                )
        # 通过检查，静默返回 None

    # ——————————————————————————————————————————————————————
    # 安全检查：解析第一个关键词只能是SELECT
    # 放在私有方法里面，职责清晰，方便单独测试
    # ——————————————————————————————————————————————————————
    def _parse_check(self, sql: str) -> None:
        parsed = sqlparse.parse(sql)[0]  # 解析SQL
        first_token = parsed.get_type()  # 获取语句类型
        if first_token != "SELECT":
            raise SQLGenerationError("只允许SELECT查询")