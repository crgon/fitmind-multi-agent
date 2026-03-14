# 第一组：Python 标准库
import uuid
from abc import ABC
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict

# 第二组：空一行，第三方库（比如 langchain）
# 第三组：空一行，本项目内部模块

class AgentStatus(Enum):
    SUCCESS         = "success"
    ERROR           = "error"
    PARTIAL_SUCCESS = "partial_success"



# @dataclass 自动帮你生成 __init__ 方法
# 你只需要声明字段，不用手写构造函数

@dataclass
class AgentRequest:
    #————  必填字段  ——————————————————————————————————
    task: str
    # 这是用户的原始问题，使用自然语言
    # 没有任务，Agent不知道需要做什么

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # 本次请求的唯一ID
    # 使用UUID

    # ————  可选字段  ——————————————————————————————————
    context: Optional[List[Dict[str, str]]] = None
    #对话历史，让 Agent 理解上下文
    # 第一轮可能没有历史

    timeout_seconds: int = 30
    #超时限制

    allowed_sources: Optional[List[str]] = None
    #限制查询范围
    user_id: Optional[str] = None


@dataclass
class AgentResponse:
    # ── 必填字段 ──────────────────────────────
    session_id: str
    # 和 Request 的 session_id 对应
    # 作用：Coordinator 收到响应时，知道这是哪个请求的结果

    status: AgentStatus
    # 执行结果状态
    # Coordinator 根据这个决定：展示结果？重试？降级？

    # ── 结果字段 ──────────────────────────────
    content: Optional[str] = None
    # Agent 的回答内容，自然语言
    # 例："上季度销售额为320万，同比增长15%"
    # ERROR 时为 None

    sources: Optional[List[str]] = None
    # 结果来源，必须有，不然无法溯源
    # SQL场景：["SELECT * FROM orders WHERE ..."]  ← 执行的SQL语句
    # RAG场景：["doc_id_123 第3段", "doc_id_456 第1段"]  ← 检索到的文档片段
    # 实习中 Code Review 必查这个字段

    # ── 错误字段 ──────────────────────────────
    error_code: Optional[str] = None
    # 错误类型，用字符串常量
    # 例："DB_TIMEOUT"、"EMPTY_RESULT"、"INVALID_SQL"
    # 和 exceptions.py 里定义的错误码对应

    error_message: Optional[str] = None
    # 人类可读的错误描述
    # 例："数据库连接超时，已重试3次"

    # ── 监控字段 ──────────────────────────────
    elapsed_ms: Optional[int] = None
    # 执行耗时，单位毫秒
    # 作用：性能监控，发现慢查询
    # 例：elapsed_ms=2340 说明这次查询花了2.3秒

