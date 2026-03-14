# ============================================================
# coordinator/router.py —— 路由策略
# ============================================================
import json
from enum import Enum
from dataclasses import dataclass
from typing import List


# ── 路由类型 ────────────────────────────────────────────────
class RouteType(Enum):
    SQL_ONLY   = "sql_only"    # 只派给 SQLAgent
    RAG_ONLY   = "rag_only"    # 只派给 RAGAgent
    SEQUENTIAL = "sequential"  # 串行：先SQL再RAG，后者依赖前者结果
    PARALLEL   = "parallel"    # 并行：同时派给两个，结果互相独立


# ── 路由决策数据类 ───────────────────────────────────────────
@dataclass
class RouteDecision:
    route_type: RouteType   # 派给谁
    reasoning:  str         # 路由理由，给日志用
    order:      List[str]   # 执行顺序，比如 ["sql", "rag"]


# ── Router 主类 ─────────────────────────────────────────────
class Router:

    def __init__(self, llm):
        # 依赖注入：Router 不自己创建 LLM，由外部传进来
        # 好处：测试时可以传入 mock 对象，不需要真实调用 API
        self.llm = llm

        self._prompt_template = """
你是一个智能路由助手。根据用户问题，判断应该调用哪个Agent。

可用Agent：
- SQLAgent：处理结构化数据查询、数字统计、销售分析等
- RAGAgent：处理文档检索、政策查询、原因分析、非结构化信息

路由规则：
- 只需要数据查询 → sql_only
- 只需要文档检索 → rag_only
- 需要数据+文档（后者依赖前者）→ sequential，order为["sql","rag"]
- 需要数据+文档（互相独立）→ parallel，order为["sql","rag"]

用户问题：{query}

只输出JSON，不要有其他内容：
{{"route_type": "类型", "reasoning": "原因", "order": ["执行顺序"]}}
"""

    def decide(self, query: str) -> RouteDecision:
        # 第一步：把 query 填入 prompt
        prompt = self._prompt_template.format(query=query)

        # 第二步：调用 LLM
        raw_response = self.llm.invoke(prompt)

        # 第三步：解析 JSON，处理 LLM 返回格式异常的情况
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError:
            # LLM 没有返回合法 JSON，使用最保险的默认策略
            # SEQUENTIAL：先SQL再RAG，顺序执行，避免并行依赖问题
            return RouteDecision(
                route_type=RouteType.SEQUENTIAL,
                reasoning="LLM返回格式异常，使用默认路由策略",
                order=["sql", "rag"],
            )

        # 第四步：构建并返回 RouteDecision
        return RouteDecision(
            route_type=RouteType(data.get("route_type", "sequential")),
            reasoning=data.get("reasoning", "无原因"),
            order=data.get("order", ["sql", "rag"]),
        )