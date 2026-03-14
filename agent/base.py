from abc import ABC, abstractmethod
# ABC = Abstract Base Class 抽象基类
# abstractmethod = 强制子类实现的装饰器

from dataclasses import dataclass
# 用于定义数据类

import logging
# Python 内置日志模块

import time
# 用于计算耗时

from .shared.models import AgentRequest, AgentResponse, AgentStatus
# 从我们设计的 models.py 导入
# . 表示当前包，这是相对导入

class BaseAgent(ABC):
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.agent_name = self.__class__.__name__
        # 同上，自动获取类名，不需要手动传入

    def __log(self, message: str, level: str = "info") -> None:
        # 拼接统一格式：[Agent名字] 消息内容
        formatted = f"[{self.agent_name}] {message}"

        # getattr 动态获取方法：
        # getattr(self.logger, "info")  → self.logger.info
        # getattr(self.logger, "error") → self.logger.error
        # 好处：不用写 if/elif 判断 level，一行搞定
        log_func = getattr(self.logger, level)
        log_func(formatted)

    def _validate(self, request: AgentRequest) -> bool:
        # 检查1：request 本身不能是 None
        if request is None:
            self.__log("验证失败：request 为 None", level="error")
            return False

        # 检查2：task 不能是空字符串
        # not request.task 会捕获 None 和 "" 两种情况
        if not request.task:
            self.__log("验证失败：task 为空", level="error")
            return False

        # 检查3：session_id 不能是空字符串
        if not request.session_id:
            self.__log("验证失败：session_id 为空", level="error")
            return False

        # 三项全部通过才返回 True
        return True

    def _handle_error(
            self,
            e: Exception,
            request: AgentRequest
    ) -> AgentResponse:

        # 根据异常类型，映射到对应的错误码
        # 错误码是字符串常量，和 exceptions.py 里的定义对应
        if isinstance(e, TimeoutError):
            error_code = "TIMEOUT"
        elif isinstance(e, ValueError):
            error_code = "INVALID_INPUT"
        elif isinstance(e, ConnectionError):
            error_code = "CONNECTION_ERROR"
        else:
            # 未知错误统一归类
            error_code = "UNKNOWN_ERROR"

        # str(e) 把异常对象转成人类可读的字符串
        # 例：str(TimeoutError("数据库连接超时")) → "数据库连接超时"
        error_message = str(e)

        self.__log(f"执行失败: {error_code} - {error_message}", level="error")

        # 返回标准 AgentResponse，而不是抛出异常
        # Coordinator 收到后根据 status=ERROR 决定下一步
        return AgentResponse(
            session_id=request.session_id,  # 和 Request 对应，方便追踪
            status=AgentStatus.ERROR,  # 标记为错误状态
            content=None,  # 出错时没有内容
            error_code=error_code,  # 错误类型
            error_message=error_message,  # 错误详情
        )

    @abstractmethod
    def _process(self, request: AgentRequest) -> AgentResponse:
        """
        执行 Agent 的核心任务，子类必须实现此方法。

        SQLAgent 实现：自然语言 → 生成SQL → 执行 → 返回结果
        RAGAgent 实现：向量检索 → rerank → 返回相关段落
        """
        pass  # 基类不实现，pass 是占位符

    def run(self, request: AgentRequest) -> AgentResponse:

        # ① 记录收到请求
        self.__log(f"收到请求: session_id={request.session_id}, task={request.task}")

        # ② 验证输入，不合法直接返回错误，不进入执行流程
        if not self._validate(request):
            return AgentResponse(
                session_id=request.session_id if request else "unknown",
                status=AgentStatus.ERROR,
                error_code="INVALID_INPUT",
                error_message="请求参数验证失败",
            )

        # ③ 记录开始时间，用于计算耗时
        start_time = time.time()

        try:
            # ④ 调用子类实现的核心方法
            # BaseAgent 不知道也不关心里面具体做了什么
            response = self._process(request)

            # ⑤ 计算耗时，单位转换为毫秒
            # time.time() 返回秒（浮点数），乘以1000转毫秒，int()取整
            elapsed_ms = int((time.time() - start_time) * 1000)

            # ⑥ 把耗时写入 response，供监控系统使用
            response.elapsed_ms = elapsed_ms

            # ⑦ 记录成功日志
            self.__log(f"执行完成: 耗时{elapsed_ms}ms, status={response.status}")

            # ⑧ 返回结果给 Coordinator
            return response

        except Exception as e:
            # 任何未捕获的异常都在这里统一处理
            # 返回标准错误 Response，而不是让异常向上传播
            return self._handle_error(e, request)


