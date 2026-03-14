# rag_agent/retriever.py
import os
from dataclasses import dataclass, field
from typing import List
from openai import OpenAI
from dotenv import load_dotenv
import chromadb

load_dotenv()

# ── 文档块数据类 ──────────────────────────────────────────────
@dataclass
class DocumentChunk:
    chunk_id: str    # 唯一标识，比如 "文档一_chunk_0"
    content:  str    # 文档块的文字内容
    source:   str    # 来源文件名

# ── 检索结果数据类 ────────────────────────────────────────────
@dataclass
class RetrievalResult:
    query:   str                        # 原始查询
    chunks:  List[DocumentChunk]        # 检索到的文档块
    scores:  List[float]                # 对应的相似度分数


class Retriever:

    def __init__(self, docs_dir: str, db_path: str = "./chroma_db"):
        # docs_dir：文档目录路径
        # db_path： ChromaDB 存储路径

        # ── 初始化千问 Embedding 客户端 ──────────────────
        self.embed_client = OpenAI(
            api_key  = os.getenv('DASHSCOPE_API_KEY'),    # 从环境变量读取
            base_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1',    # 千问接口地址
        )
        self.embed_model = "text-embedding-v3"

        # ── 初始化 ChromaDB ───────────────────────────────
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        # PersistentClient：数据持久化到磁盘，重启后不丢失
        # 对比 Client()：数据只在内存，重启后丢失

        self.collection = self.chroma_client.get_or_create_collection(
            name = "fitmind_docs"
            # get_or_create：存在就获取，不存在就创建
            # 避免重复创建报错
        )

        self.docs_dir = docs_dir

    def _embed(self, text: str) -> List[float]:
        """把文字转成向量，内部工具方法"""
        resp = self.embed_client.embeddings.create(
            model = self.embed_model,
            input = text,    # 传入什么？
        )
        return resp.data[0].embedding          # 从resp里取出向量

    def _chunk_text(self, text: str, chunk_size: int = 500,
                    overlap: int = 100) -> List[str]:
        """把长文本切成带重叠的小块"""
        chunks = []
        start  = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap    # 下一块从哪里开始？（考虑重叠）
        return chunks

    def load_documents(self) -> int:
        """
        离线阶段：读取docs_dir里所有txt文件
        切块 → embedding → 存入ChromaDB
        返回：存入的文档块总数
        """
        # 先检查集合里已有多少数据
        existing_count = self.collection.count()
        if existing_count > 0:
            print(f"文档已加载（{existing_count}个块），跳过")
            return existing_count  # 直接返回，不重复加载
        total = 0
        for filename in os.listdir(self.docs_dir):
            if not filename.endswith(".txt"):
                continue

            filepath = os.path.join(self.docs_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

            chunks = self._chunk_text(text)

            for i, chunk_content in enumerate(chunks):
                chunk_id = f"{filename}_chunk_{i}"
                vector   = self._embed(chunk_content)

                self.collection.add(
                    ids        = [chunk_id],      # 唯一ID
                    embeddings = [vector],      # 向量
                    documents  = [chunk_content],      # 原始文本
                    metadatas  = [{"source": filename}],
                )
                total += 1

        return total

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """
        在线阶段：用query检索最相关的文档块
        """
        # 第一步：把query向量化
        query_vector = self._embed(query)

        # 第二步：在ChromaDB里检索
        results = self.collection.query(
            query_embeddings = [query_vector],    # 传入query向量
            n_results        = top_k,      # 返回几个结果
        )

        # 第三步：把结果转成 DocumentChunk 列表
        chunks = []
        scores = []
        for i, doc in enumerate(results["documents"][0]):
            chunks.append(DocumentChunk(
                chunk_id = results["ids"][0][i],
                content  = doc,     # 文档块内容
                source   = results["metadatas"][0][i]["source"],
            ))
            scores.append(results["distances"][0][i])

        return RetrievalResult(
            query  = query,
            chunks = chunks,
            scores = scores,
        )

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "E:/code/agent_project")

    DOCS_DIR = "E:/code/agent_project/agent/rag_agent/docs"
    DB_PATH  = "E:/code/agent_project/chroma_db"

    retriever = Retriever(docs_dir=DOCS_DIR, db_path=DB_PATH)

    # 第一步：加载文档
    print("正在加载文档...")
    count = retriever.load_documents()
    print(f"✅ 加载完成，共 {count} 个文档块")

    # 第二步：测试检索
    print("\n正在检索...")
    result = retriever.retrieve("跑步后腿酸怎么办", top_k=3)
    print(f"✅ 检索到 {len(result.chunks)} 个相关块")
    for i, (chunk, score) in enumerate(zip(result.chunks, result.scores)):
        print(f"\n  [{i+1}] 来源：{chunk.source}")
        print(f"       相似度：{score:.4f}")
        print(f"       内容：{chunk.content[:80]}...")