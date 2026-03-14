# rag_agent/reranker.py
import os
from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv
import dashscope
from dashscope import TextReRank

from .retriever import RetrievalResult, DocumentChunk

load_dotenv()


@dataclass
class RerankResult:
    query:   str
    chunks:  List[DocumentChunk]  # 重排后的文档块（已按相关性排序）
    scores:  List[float]          # 对应的 relevance_score（越高越相关）


class Reranker:

    def __init__(self, top_n: int = 3):
        # top_n：精排后保留几个文档块
        # 不需要注入LLM，rerank模型是独立的API
        dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")   # 从环境变量读取
        self.top_n        = top_n
        self.model        = "gte-rerank"

    def rerank(self, retrieval_result: RetrievalResult) -> RerankResult:
        """
        对检索结果重新精排
        输入：RetrievalResult（retriever的输出）
        输出：RerankResult（精排后的Top-N文档块）
        """
        # 第一步：从检索结果里取出文档内容列表
        documents = [chunk.content for chunk in retrieval_result.chunks]
        # 取出所有文档块的文字内容，组成列表

        # 第二步：调用千问 rerank API
        resp = TextReRank.call(
            model     = self.model,
            query     = retrieval_result.query,              # 原始查询是什么？
            documents = documents,              # 传入文档列表
            top_n     = self.top_n,              # 保留几个？
        )

        # 第三步：解析结果，按 relevance_score 排序已经由API完成
        reranked_chunks = []
        reranked_scores = []

        for item in resp.output.results:
            original_index = item.index
            # item.index 是原始列表的下标
            # 比如 index=2 说明原来第3个文档块排到前面来了

            reranked_chunks.append(
                retrieval_result.chunks[original_index]   # 用index取原始的DocumentChunk
            )
            reranked_scores.append(
                item.relevance_score                      # 取relevance_score字段
            )

        return RerankResult(
            query  = retrieval_result.query,    # 原始查询
            chunks = reranked_chunks,
            scores = reranked_scores,
        )


# ── 验证代码 ──────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "E:/code/agent_project")

    from agent.rag_agent.retriever import Retriever

    DOCS_DIR = "E:/code/agent_project/agent/rag_agent/docs"
    DB_PATH  = "E:/code/agent_project/chroma_db"

    # 第一步：检索
    retriever        = Retriever(docs_dir=DOCS_DIR, db_path=DB_PATH)
    retrieval_result = retriever.retrieve("跑步后腿酸怎么办", top_k=5)

    print(f"检索结果（重排前，按向量距离）：")
    for i, (chunk, score) in enumerate(
        zip(retrieval_result.chunks, retrieval_result.scores)
    ):
        print(f"  [{i+1}] {chunk.source[:15]}... 距离={score:.4f}")

    # 第二步：精排
    reranker      = Reranker(top_n=3)
    rerank_result = reranker.rerank(retrieval_result)

    print(f"\n重排结果（按相关性）：")
    for i, (chunk, score) in enumerate(
        zip(rerank_result.chunks, rerank_result.scores)
    ):
        print(f"  [{i+1}] {chunk.source[:15]}... 相关性={score:.4f}")
        print(f"       {chunk.content[:60]}...")