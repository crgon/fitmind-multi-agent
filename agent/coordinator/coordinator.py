# ============================================================
# coordinator/coordinator.py —— 核心协调逻辑
# ============================================================
import logging
from typing import List

from .router import Router, RouteType, RouteDecision
from ..shared.models import AgentRequest, AgentResponse, AgentStatus
from ..shared.exceptions import AgentBaseError


class Coordinator:

    def __init__(self, llm, sql_agent, rag_agent):
        # 三个依赖全部从外部注入，不在内部自己创建
        # 好处：测试时可以传入 mock 对象，灵活替换
        self.llm       = llm
        self.sql_agent = sql_agent
        self.rag_agent = rag_agent
        self.router    = Router(llm)
        self.logger    = logging.getLogger(self.__class__.__name__)

        # LLM 合并两份结果时用的提示词
        self._merge_prompt = """
你需要将来自两个来源的信息合并成一个连贯的回答。

数据查询结果（SQLAgent）：
{sql_content}

文档检索结果（RAGAgent）：
{rag_content}

请综合以上信息，给出完整、连贯的回答，不要分段罗列。
"""

    # ──────────────────────────────────────────────────────
    # 对外唯一入口：Coordinator 只暴露这一个方法给外部
    # ──────────────────────────────────────────────────────
    def run(self, query: str) -> AgentResponse:
        # 第一步：构建 AgentRequest，session_id 自动生成
        request = AgentRequest(task=query)

        # 第二步：路由决策，决定派给谁
        decision = self.router.decide(query=query)

        self.logger.info(
            f"路由决策: {decision.route_type}, 原因: {decision.reasoning}"
        )

        # 第三步：根据路由类型分支执行
        try:
            if decision.route_type == RouteType.SQL_ONLY:
                return self._run_sql_only(request)

            elif decision.route_type == RouteType.RAG_ONLY:
                return self._run_rag_only(request)

            elif decision.route_type == RouteType.SEQUENTIAL:
                return self._run_sequential(request)

            elif decision.route_type == RouteType.PARALLEL:
                return self._run_parallel(request)

        except AgentBaseError as e:
            # 捕获所有 Agent 相关错误，返回标准错误响应
            return AgentResponse(
                session_id    = request.session_id,
                status        = AgentStatus.ERROR,
                error_code    = "COORDINATOR_ERROR",
                error_message = str(e),
            )

    # ──────────────────────────────────────────────────────
    # 四种执行策略
    # ──────────────────────────────────────────────────────
    def _run_sql_only(self, request: AgentRequest) -> AgentResponse:
        # 直接透传给 SQLAgent，结果原样返回
        return self.sql_agent.run(request)

    def _run_rag_only(self, request: AgentRequest) -> AgentResponse:
        # 直接透传给 RAGAgent，结果原样返回
        return self.rag_agent.run(request)

    def _run_sequential(self, request: AgentRequest) -> AgentResponse:
        # 第一步：先跑 SQL，拿到结构化数据
        sql_response = self.sql_agent.run(request)

        # 第二步：把 SQL 结果塞进 context，作为 RAG 的背景知识
        # context 格式必须是 List[Dict[str,str]]，和 models.py 定义一致
        rag_request = AgentRequest(
            task    = request.task,
            context = [
                {
                    "role":    "assistant",        # 表示这是已有的结果
                    "content": sql_response.content # SQL 查询到的内容
                }
            ]
        )

        # 第三步：RAG 在拥有 SQL 结果的上下文下，做文档检索和分析
        rag_response = self.rag_agent.run(rag_request)

        # 第四步：合并两份结果，用 LLM 生成连贯回答
        return self._merge(sql_response, rag_response)

    def _run_parallel(self, request: AgentRequest) -> AgentResponse:
        # 两个 Agent 用同一个 request，结果互相独立
        # 当前用串行模拟，后续可升级为 asyncio 并发
        sql_response = self.sql_agent.run(request)
        rag_response = self.rag_agent.run(request)

        # 合并结果
        return self._merge(sql_response, rag_response)

    # ──────────────────────────────────────────────────────
    # LLM 合并两份结果，生成连贯回答
    # ──────────────────────────────────────────────────────
    def _merge(
        self,
        sql_response: AgentResponse,
        rag_response: AgentResponse
    ) -> AgentResponse:

        # 把两份结果填入合并 prompt
        prompt = self._merge_prompt.format(
            sql_content = sql_response.content,
            rag_content = rag_response.content,
        )

        # 调用 LLM 生成合并后的自然语言回答
        merged_content = self.llm.invoke(prompt)

        # 合并两份来源引用，保留完整溯源链
        # or [] 处理 sources 为 None 的情况
        merged_sources = (sql_response.sources or []) + \
                         (rag_response.sources or [])

        return AgentResponse(
            session_id = sql_response.session_id,
            status     = AgentStatus.SUCCESS,
            content    = merged_content,
            sources    = merged_sources,
        )