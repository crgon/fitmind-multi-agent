# ============================================================
# shared/exceptions.py —— 统一错误类型定义
# ============================================================
#
# 继承结构：
#
# Exception                        ← Python 内置
# └── AgentBaseError               ← 所有 Agent 错误的根基类
#     ├── LLMCallError             ← 共用
#     ├── EmptyResultError         ← 共用
#     ├── AgentTimeoutError        ← 共用
#     ├── SQLGenerationError       ← SQL 专属
#     ├── DatabasePermissionError  ← SQL 专属
#     ├── RetrievalEmptyError      ← RAG 专属
#     └── DocumentTooLongError     ← RAG 专属
#
# 为什么要有根基类 AgentBaseError？
# → 可以用一个 except 捕获所有 Agent 相关错误：
#   except AgentBaseError as e: ...
# ============================================================


# ── 第一层：根基类 ──────────────────────────────────────────
class AgentBaseError(Exception):
    """所有 Agent 错误的基类，继承自 Python 内置 Exception"""
    pass


# ── 第二层：共用错误（SQL 和 RAG 都可能遇到）──────────────────

class LLMCallError(AgentBaseError):
    """LLM 调用失败，模型接口无响应或返回格式异常时触发"""
    pass

class EmptyResultError(AgentBaseError):
    """查询执行成功，但返回数据为空，无任何匹配结果时触发"""
    pass

class AgentTimeoutError(AgentBaseError):
    """Agent 执行超时，超过 AgentRequest.timeout_seconds 限制时触发"""
    pass


# ── 第三层：SQL 专属错误 ────────────────────────────────────

class SQLGenerationError(AgentBaseError):
    """自然语言转 SQL 失败，LLM 无法理解用户意图或生成无效 SQL 时触发"""
    pass

class DatabasePermissionError(AgentBaseError):
    """数据库访问权限不足，操作被拒绝时触发"""
    pass


# ── 第四层：RAG 专属错误 ────────────────────────────────────

class RetrievalEmptyError(AgentBaseError):
    """向量检索结果为空，没有找到任何相关文档片段时触发"""
    pass

class DocumentTooLongError(AgentBaseError):
    """文档内容超过 LLM 的 token 上下文限制，无法处理时触发"""
    pass