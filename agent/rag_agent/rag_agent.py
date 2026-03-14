# rag_agent/rag_agent.py
import json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from ..base import BaseAgent
from ..shared.models import AgentRequest, AgentResponse, AgentStatus
from ..shared.exceptions import RetrievalEmptyError
from .retriever import Retriever
from .reranker import Reranker


class RAGAgent(BaseAgent):

    def __init__(self, llm, docs_dir: str, db_path: str, top_k: int = 5, top_n: int = 3):
        super().__init__()
        self.llm       = llm
        self.retriever = Retriever(docs_dir=docs_dir, db_path=db_path)
        self.reranker  = Reranker(top_n=top_n)

        # 确保文档已加载
        self.retriever.load_documents()

        self._answer_prompt = """
你是一个专业的健身顾问，根据以下参考文档回答用户问题。

参考文档：
{context}

用户问题：{query}

要求：
1. 只根据参考文档内容回答，不要编造
2. 如果文档里没有答案，说"文档中未找到相关信息"
3. 回答要简洁专业
"""

    def _process(self, request: AgentRequest) -> AgentResponse:

        # 第一步：检索相关文档块
        retrieval_result = self.retriever.retrieve(
            query = request.task,      # 用户的问题
            top_k = 5,
        )

        # 第二步：检查是否有检索结果
        if not retrieval_result.chunks:
            raise RetrievalEmptyError("未检索到相关文档")

        # 第三步：精排
        rerank_result = self.reranker.rerank(retrieval_result)

        # 第四步：把文档块拼接成 context
        context = "\n\n".join([
            f"[来源：{chunk.source}]\n{chunk.content}"
            for chunk in rerank_result.chunks    # 用重排后的chunks
        ])

        # 第五步：LLM 生成回答
        prompt = self._answer_prompt.format(
            context = context,
            query   = request.task,
        )
        answer = self.llm.invoke(prompt)

        # 第六步：构建 sources 列表（去重）
        sources = list(set([
            chunk.source for chunk in rerank_result.chunks
        ]))

        return AgentResponse(
            session_id = request.session_id,
            status     = AgentStatus.SUCCESS,
            content    = answer,      # LLM生成的回答
            sources    = sources,      # 去重后的来源列表
        )

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "E:/code/agent_project")

    from agent.rag_agent.rag_agent import RAGAgent
    from agent.shared.models import AgentRequest
    from qwen_llm import QwenLLM

    DOCS_DIR = "E:/code/agent_project/agent/rag_agent/docs"
    DB_PATH  = "E:/code/agent_project/chroma_db"

    llm   = QwenLLM(model="qwen-turbo")
    agent = RAGAgent(llm=llm, docs_dir=DOCS_DIR, db_path=DB_PATH)

    result = agent.run(AgentRequest(task="跑步后腿酸怎么办？"))
    print(f"\n问题：跑步后腿酸怎么办？")
    print(f"回答：{result.content}")
    print(f"来源：{result.sources}")
    print(f"状态：{result.status}")