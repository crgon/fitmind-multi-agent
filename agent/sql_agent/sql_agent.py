# ============================================================
# sql_agent/sql_agent.py —— SQLAgent 主类
# ============================================================
import json
import logging

from .sql_executor import SQLExecutor
from .sql_generator import SQLGenerator
from ..base import BaseAgent
from ..shared.models import AgentRequest, AgentResponse, AgentStatus
from ..shared.exceptions import SQLGenerationError


class SQLAgent(BaseAgent):

    def __init__(self, llm, db_path: str, table_schema: str):
        # 必须调用父类 __init__，初始化 logger 和 agent_name
        # BaseAgent.__init__ 不接收任何参数
        super().__init__()

        self.llm          = llm
        self.db_path      = db_path
        self.table_schema = table_schema

        # ✅ 在 __init__ 里创建工具，整个生命周期只创建一次
        # 不在 _process() 里创建，避免每次请求都重复创建对象
        self.generator = SQLGenerator(llm)
        self.executor  = SQLExecutor(db_path)

        # table_schema 静态传入的原因：
        # 表结构稳定不变，启动时加载一次，所有查询共用
        # 如需动态获取：每次 _process 开始时执行 PRAGMA table_info()

    # ──────────────────────────────────────────────────────
    # _process：BaseAgent 强制实现的抽象方法
    # 这里是 SQLAgent 的全部核心逻辑
    # ──────────────────────────────────────────────────────
    def _process(self, request: AgentRequest) -> AgentResponse:

        # ── 第一步：自然语言 → SQL ─────────────────────────
        self.logger.info(f"开始生成SQL, task={request.task[:30]}...")

        try:
            gen_result = self.generator.generate(
                query        = request.task,        # ✅ 取 task 字段，是字符串
                table_schema = self.table_schema,
                user_id      = request.user_id or "unknown",  # 用 session_id 作为用户标识
            )
        except SQLGenerationError as e:
            # generate() 内部安全检查失败（生成了危险SQL）
            # 直接返回错误，不进入执行阶段
            return AgentResponse(
                session_id    = request.session_id,
                status        = AgentStatus.ERROR,
                error_code    = "SQL_GENERATION_FAILED",
                error_message = str(e),
            )

        self.logger.info(f"SQL生成成功: {gen_result.sql[:50]}...")

        # ── 第二步：执行 SQL ───────────────────────────────
        exec_result = self.executor.execute(sql=gen_result.sql)

        # 执行失败 → 返回错误
        # sources 里附上生成的 SQL，方便 Coordinator/开发者调试
        if not exec_result.success:
            return AgentResponse(
                session_id    = request.session_id,
                status        = AgentStatus.ERROR,
                error_code    = "SQL_EXECUTION_FAILED",
                error_message = exec_result.error,
                sources       = [gen_result.sql],   # ← 附上SQL，方便排查
            )

        # ── 第三步：结果为空的特殊处理 ─────────────────────
        # 执行成功但没有数据，不是错误，是正常业务情况
        if exec_result.rows_count == 0:
            return AgentResponse(
                session_id = request.session_id,
                status     = AgentStatus.SUCCESS,
                content    = "查询成功，但没有找到符合条件的数据。",
                sources    = [gen_result.sql],
            )

        # ── 第四步：格式化结果，返回成功响应 ────────────────
        # exec_result.data 是 List[Dict]，需要转成字符串放进 content
        # json.dumps 比 str() 更规范，支持中文用 ensure_ascii=False
        content = json.dumps(
            exec_result.data,
            ensure_ascii = False,   # 不转义中文
            indent       = 2,       # 格式化缩进，易于阅读
        )

        self.logger.info(f"SQL执行成功，返回 {exec_result.rows_count} 行")

        return AgentResponse(
            session_id = request.session_id,
            status     = AgentStatus.SUCCESS,
            content    = content,
            sources    = [gen_result.sql],   # SQL语句作为来源，可溯源
        )