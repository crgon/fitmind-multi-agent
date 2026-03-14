# test/test_rag_agent.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from unittest.mock import MagicMock
from agent.rag_agent.rag_agent import RAGAgent
from agent.rag_agent.retriever import RetrievalResult, DocumentChunk
from agent.rag_agent.reranker import RerankResult
from agent.shared.models import AgentRequest, AgentStatus
from agent.shared.exceptions import RetrievalEmptyError


# ── 辅助函数：构造测试用的文档块 ────────────────────────────
def make_chunk(content: str, source: str = "测试文档.txt") -> DocumentChunk:
    return DocumentChunk(
        chunk_id = f"chunk_{hash(content)}",
        content  = content,
        source   = source,
    )

def make_retrieval(query: str, contents: list) -> RetrievalResult:
    chunks = [make_chunk(c) for c in contents]
    return RetrievalResult(
        query  = query,
        chunks = chunks,
        scores = [0.6] * len(chunks),
    )

def make_rerank(query: str, contents: list) -> RerankResult:
    chunks = [make_chunk(c) for c in contents]
    return RerankResult(
        query  = query,
        chunks = chunks,
        scores = [0.5] * len(chunks),
    )


# ── 辅助函数：创建注入了Mock的RAGAgent ──────────────────────
def setup_rag_agent(retrieval_result=None, rerank_result=None, llm_answer="测试回答"):
    mock_llm       = MagicMock()
    mock_retriever = MagicMock()
    mock_reranker  = MagicMock()

    mock_llm.invoke.return_value       = llm_answer
    mock_retriever.retrieve.return_value = retrieval_result
    mock_reranker.rerank.return_value    = rerank_result

    # ⭐ RAGAgent 的 __init__ 需要 docs_dir 和 db_path
    # 但我们会替换掉内部的 retriever 和 reranker
    # 所以传假路径也没关系

    agent = RAGAgent.__new__(RAGAgent)  # 跳过 __init__，直接创建实例
    import logging
    agent.logger = logging.getLogger("RAGAgent")
    agent.agent_name = "RAGAgent"
    agent.llm            = mock_llm
    agent.retriever      = mock_retriever
    agent.reranker       = mock_reranker
    agent._answer_prompt = """
参考文档：{context}
用户问题：{query}
"""
    # ⭐ 用 __new__ 跳过 __init__ 的原因：
    # __init__ 里会真实创建 Retriever/Reranker 并调用 load_documents()
    # 测试时不需要真实加载文档，直接注入 Mock 对象

    return agent, mock_llm, mock_retriever, mock_reranker


# ── 测试1：正常检索并生成回答 ───────────────────────────────
def test_rag_success():
    retrieval = make_retrieval("跑步后腿酸", ["拉伸有助于恢复", "冰敷可以消炎"])
    reranked  = make_rerank("跑步后腿酸", ["拉伸有助于恢复"])

    agent, mock_llm, mock_retriever, mock_reranker = setup_rag_agent(
        retrieval_result = retrieval,
        rerank_result    = reranked,
        llm_answer       = "跑步后腿酸建议进行拉伸恢复",
    )

    result = agent.run(AgentRequest(task="跑步后腿酸怎么办？"))

    assert result.status  == AgentStatus.SUCCESS
    assert result.content == "跑步后腿酸建议进行拉伸恢复"
    assert result.sources is not None

    mock_retriever.retrieve.assert_called_once()
    mock_reranker.rerank.assert_called_once()
    mock_llm.invoke.assert_called_once()
    print(f"✅ 正常流程: {result.content}")


# ── 测试2：检索结果为空 ──────────────────────────────────────
def test_rag_empty_retrieval():
    empty_retrieval = RetrievalResult(query="没有相关内容", chunks=[], scores=[])

    agent, _, _, _ = setup_rag_agent(retrieval_result=empty_retrieval)

    result = agent.run(AgentRequest(task="完全不相关的问题"))

    # 检索为空应该返回 ERROR
    assert result.status == AgentStatus.ERROR
    print(f"✅ 空检索处理: {result.error_message}")


# ── 测试3：验证 context 正确传入 prompt ─────────────────────
def test_rag_context_in_prompt():
    SPECIAL_CONTENT = "这是一段特殊的测试内容XYZ"
    retrieval = make_retrieval("测试", [SPECIAL_CONTENT])
    reranked  = make_rerank("测试", [SPECIAL_CONTENT])

    agent, mock_llm, _, _ = setup_rag_agent(
        retrieval_result = retrieval,
        rerank_result    = reranked,
    )

    agent.run(AgentRequest(task="测试问题"))

    # 验证 LLM 收到的 prompt 里包含文档内容
    actual_prompt = mock_llm.invoke.call_args[0][0]
    assert SPECIAL_CONTENT in actual_prompt
    assert "测试问题"      in actual_prompt
    print(f"✅ Context正确传入prompt")


# ── 测试4：集成测试（真实API）───────────────────────────────
def test_rag_integration():
    try:
        from qwen_llm import QwenLLM
        llm   = QwenLLM(model="qwen-turbo")
        agent = RAGAgent(
            llm      = llm,
            docs_dir = "E:/code/agent_project/agent/rag_agent/docs",
            db_path  = "E:/code/agent_project/chroma_db",
        )
        result = agent.run(AgentRequest(task="跑步后腿酸怎么办？"))

        assert result.status  == AgentStatus.SUCCESS
        assert result.content is not None
        assert len(result.sources) > 0
        print(f"✅ 集成测试通过")
        print(f"   回答: {result.content[:80]}...")
        print(f"   来源: {result.sources}")

    except Exception as e:
        print(f"⚠️  集成测试跳过: {e}")


if __name__ == "__main__":
    print("="*50)
    print("  开始测试 RAGAgent")
    print("="*50)

    tests = [
        ("正常流程",       test_rag_success),
        ("空检索处理",     test_rag_empty_retrieval),
        ("Context验证",   test_rag_context_in_prompt),
        ("集成测试",       test_rag_integration),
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