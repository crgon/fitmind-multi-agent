# FitMind Multi-Agent System



面向健身场景的智能问答系统，用自然语言与运动数据和专业文档交互。



![](https://jcnzdtxpvvg8.feishu.cn/space/api/box/stream/download/asynccode/?code=OTcyMDVkZTA1OTRlM2ZjNDM4YTJhZWJkNGMxN2ZkZTBfZjh4RlJYUmQzSGxrZHhLR3VUWFRMZmM5SlJCbHVUNklfVG9rZW46WVVJcWJwZktRbzdZbnZ4Nm9GVGNyQml5bnRoXzE3NzM0NjQ0Mzg6MTc3MzQ2ODAzOF9WNA)



## 项目简介



用户用自然语言提问，系统自动判断问题类型并路由到对应Agent：



* **数据类问题**（"我上周跑了多少公里？"）→ SQLAgent 查询数据库

* **知识类问题**（"跑步后怎么恢复？"）→ RAGAgent 检索专业文档

* **综合类问题**（"根据我的数据给出训练建议"）→ 两者协同，结果合并



## 系统架构



```plain&#x20;text
用户输入
    │
    ▼
Coordinator（协调层）
    │
    ├── Router（LLM驱动的智能路由）
    │       └── 判断：SQL_ONLY / RAG_ONLY / SEQUENTIAL / PARALLEL
    │
    ├── SQLAgent（结构化数据查询）
    │       ├── SQLGenerator：自然语言 → SQL（LLM生成 + 安全检查）
    │       └── SQLExecutor：SQL → 执行结果（SQLite）
    │
    └── RAGAgent（非结构化文档检索）
            ├── Retriever：向量召回（千问Embedding + ChromaDB）
            ├── Reranker：精排（千问gte-rerank）
            └── LLM生成最终回答
```



## 技术栈



| 组件        | 技术选型                        |
| --------- | --------------------------- |
| LLM       | 千问 qwen-turbo（OpenAI兼容接口）   |
| Embedding | 千问 text-embedding-v3（1024维） |
| Rerank    | 千问 gte-rerank               |
| 向量数据库     | ChromaDB（持久化存储）             |
| 结构化数据库    | SQLite                      |
| 本地调试模型    | Ollama + qwen3:4b           |



## 项目结构



```plain&#x20;text
agent_project/
├── agent/
│   ├── base.py                    # BaseAgent 抽象基类（模板方法模式）
│   ├── shared/
│   │   ├── models.py              # AgentRequest / AgentResponse 数据类
│   │   └── exceptions.py         # 统一异常体系
│   ├── coordinator/
│   │   ├── coordinator.py        # 核心协调逻辑（四种路由策略）
│   │   └── router.py             # LLM驱动的路由决策
│   ├── sql_agent/
│   │   ├── sql_generator.py      # 自然语言 → SQL（含安全检查）
│   │   ├── sql_executor.py       # SQL执行（SQLite）
│   │   └── sql_agent.py          # SQLAgent 主类
│   └── rag_agent/
│       ├── retriever.py          # 向量召回（Embedding + ChromaDB）
│       ├── reranker.py           # 两阶段精排
│       ├── rag_agent.py          # RAGAgent 主类
│       └── docs/                 # 健身专业文档库（5篇）
├── base_llm.py                   # BaseLLM 适配器基类
├── qwen_llm.py                   # 千问 LLM 适配器
├── ollama_llm.py                 # Ollama 本地 LLM 适配器
├── test/
│   ├── test_sql_executor.py      # SQLExecutor 单元测试（5个）
│   ├── test_sql_generator.py     # SQLGenerator Mock测试（3个）
│   ├── test_sql_agent_*.py       # SQLAgent 集成测试（4个）
│   ├── test_router.py            # Router Mock测试（6个）
│   ├── test_coordinator.py       # Coordinator Mock测试（5个）
│   ├── test_rag.py               # RAGAgent 单元+集成测试（4个）
│   └── test_full_pipeline.py     # 全链路集成测试（3个）
└── .env                          # API Key（不提交Git）
```



## 快速开始



### 1. 安装依赖



```bash
pip install openai chromadb dashscope python-dotenv sqlparse
```



### 2. 配置环境变量



创建 `.env` 文件：



```plain&#x20;text
DASHSCOPE_API_KEY=你的千问API Key
```



### 3. 初始化向量数据库



```bash
cd agent_project
python -m agent.rag_agent.retriever
```



### 4. 运行全链路测试



```bash
python test/test_full_pipeline.py
```



### 5. 使用示例



```python
from agent.coordinator.coordinator import Coordinator
from agent.sql_agent.sql_agent import SQLAgent
from agent.rag_agent.rag_agent import RAGAgent
from qwen_llm import QwenLLM

llm = QwenLLM(model="qwen-turbo")

coordinator = Coordinator(
    llm       = llm,
    sql_agent = SQLAgent(llm=llm, db_path="fitmind.db", table_schema=TABLE_SCHEMA),
    rag_agent = RAGAgent(llm=llm, docs_dir="agent/rag_agent/docs", db_path="chroma_db"),
)

result = coordinator.run("我上周跑了多少公里？")
print(result.content)
```



## 测试覆盖



```plain&#x20;text
SQLExecutor  单元测试    5/5  ✅
SQLGenerator Mock测试    3/3  ✅
SQLAgent     集成测试    4/4  ✅
Router       Mock测试    6/6  ✅
Coordinator  Mock测试    5/5  ✅
RAGAgent     单元+集成   4/4  ✅
全链路测试               3/3  ✅
─────────────────────────────
总计                    30/30 ✅
```



## 核心设计决策



### 1. 模板方法模式（BaseAgent）



所有 Agent 继承 `BaseAgent`，只需实现 `_process()`，

验证、计时、日志、错误处理由基类统一处理。



```python
class BaseAgent(ABC):
    def run(self, request):           # 公开入口，不可重写
        self._validate(request)
        return self._process(request) # 子类实现业务逻辑

    @abstractmethod
    def _process(self, request): ...  # 子类必须实现
```



### 2. 适配器模式（LLM统一接口）



所有 LLM 对外暴露统一的 `invoke(prompt) -> str` 接口，

切换 LLM 只需换适配器，业务代码零修改。



```python
# 本地调试
llm = OllamaLLM(model="qwen3:4b")

# 生产环境
llm = QwenLLM(model="qwen-turbo")

# 以上两行可以互换，其余代码不变
```



### 3. 两阶段检索（RAG）



```plain&#x20;text
向量召回（Top-20）→ 精排（Top-3）→ LLM生成
    毫秒级            API调用         最终回答

不直接用精排的原因：对全量文档精排耗时且昂贵
先用向量检索缩小候选集，再精排保证质量
```



### 4. 依赖注入



所有组件从外部注入依赖，不在内部创建，

方便测试时替换为 Mock 对象。



```python
# ✅ 依赖注入：可测试
class SQLAgent(BaseAgent):
    def __init__(self, llm, db_path, table_schema):
        self.llm = llm  # 外部传入

# ❌ 硬编码：难测试
class SQLAgent(BaseAgent):
    def __init__(self):
        self.llm = QwenLLM()  # 内部创建，无法替换
```



## 安全设计



SQL 生成有三层防御：



```plain&#x20;text
第一层：关键词黑名单（UPDATE/DELETE/DROP...）
第二层：sqlparse 语句类型检查（只允许SELECT）
第三层：数据库只读权限（即使前两层绕过也无法写入）
```



## 文档库



| 文档  | 内容                  |
| --- | ------------------- |
| 文档一 | 跑步技术与损伤预防的生物力学基础    |
| 文档二 | 运动营养与恢复的循证实践指南      |
| 文档三 | 基于周期化的科学训练计划设计      |
| 文档四 | 常见跑步损伤的循证处理指南       |
| 文档五 | 力量训练对耐力跑者表现提升的机制与实践 |

