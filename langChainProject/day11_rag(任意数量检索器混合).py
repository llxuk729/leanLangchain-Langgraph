# 通用的混合检索器
# 它具备：
# ✔ 任意数量检索器
# ✔ 动态权重
# ✔ 三种融合策略
# ✔ 完全兼容 LangChain v1.0+
# ✔ 可扩展（你可以随时加 BM25、向量、关键词、规则检索器）

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行
# 关闭 LangSmith 追踪
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_ENDPOINT"] = ""
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings # 如果你用OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv(verbose=True)
os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")
from typing import  List, Optional, Literal
from pydantic import Field

# ================== 1. 准备数据 ==================
# 创建一些示例文档
documents = [
    "LangChain是一个用于开发由语言模型驱动的应用程序的框架。",
    "RAG (Retrieval-Augmented Generation) 结合了检索和生成的能力。",
    "Chroma是一个开源的向量数据库，专为AI应用设计，易于与LangChain集成。",
    "BM25是一种经典的搜索引擎排名算法，常用于全文检索。",
    "在RAG系统中，我们经常使用向量搜索，但BM25可以作为很好的补充。"
]

# 将文本转换为LangChain的Document对象
from langchain_core.documents import Document
docs = [Document(page_content=text) for text in documents]

# ================== 2. 文本切分 ==================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)
split_docs = text_splitter.split_documents(docs)

print(f"切分后得到了 {len(split_docs)} 个文档块")

# ================== 3. 初始化 Embeddings ==================
# 这里使用OpenAI，你需要设置环境变量 OPENAI_API_KEY
# 如果没有Key，可以使用HuggingFace的本地模型
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
embeddings = HuggingFaceEmbeddings(
model_name="BAAI/bge-large-zh-v1.5",
    model_kwargs={'device': 'cpu'},  # 如果有 GPU，改为 'cuda'
    encode_kwargs={
        'normalize_embeddings': True,  # BGE 模型推荐归一化
        'batch_size': 32  # 批量处理大小
    }
)

# ================== 4. 构建 Chroma 向量存储 ==================
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    collection_name="my_collection"
)

# 从向量存储创建检索器
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ================== 5. 构建 BM25 检索器 ==================
bm25_retriever = BM25Retriever.from_documents(
    split_docs,
    k=3  # 返回最相关的3个文档
)

# ================== 6. 自定义混合检索器  ==================

class HybridRetriever(BaseRetriever):
    retrievers: List[BaseRetriever] = Field(default_factory=list)
    weights: Optional[List[float]] = None
    mode: Literal["weighted", "rrf", "weighted_rrf"] = "weighted"
    k: int = 60
    top_n: int = 5

    def __init__(
        self,
        retrievers: List[BaseRetriever],
        weights: Optional[List[float]] = None,
        mode: str = "weighted",
        k: int = 60,
        top_n: int = 5,
    ):
        super().__init__(
            retrievers=retrievers,
            weights=weights or [1.0] * len(retrievers),
            mode=mode,
            k=k,
            top_n=top_n,
        )

    # -----------------------------
    # 核心检索逻辑
    # -----------------------------
    def _get_relevant_documents(self, query: str, *, run_manager=None):
        if self.mode == "weighted":
            return self._weighted_fusion(query)
        elif self.mode == "rrf":
            return self._rrf_fusion(query)
        elif self.mode == "weighted_rrf":
            return self._weighted_rrf_fusion(query)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    # -----------------------------
    # 1. 简单加权融合
    # -----------------------------
    def _weighted_fusion(self, query: str):
        results = []

        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for d in docs:
                d.metadata["weight"] = weight
            results.extend(docs)

        # 去重 + 累加权重
        unique = {}
        for d in results:
            key = d.page_content
            if key not in unique:
                unique[key] = d
            else:
                unique[key].metadata["weight"] += d.metadata["weight"]

        sorted_docs = sorted(unique.values(), key=lambda x: -x.metadata["weight"])
        return sorted_docs[:self.top_n]

    # -----------------------------
    # 2. 标准 RRF 融合
    # -----------------------------
    def _rrf_fusion(self, query: str):
        scores = {}

        for retriever in self.retrievers:
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                key = doc.page_content
                score = 1.0 / (self.k + rank)
                if key not in scores:
                    scores[key] = {"doc": doc, "score": 0.0}
                scores[key]["score"] += score

        sorted_docs = sorted(scores.values(), key=lambda x: -x["score"])
        return [item["doc"] for item in sorted_docs[:self.top_n]]

    # -----------------------------
    # 3. 加权 RRF 融合
    # -----------------------------
    def _weighted_rrf_fusion(self, query: str):
        scores = {}

        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                key = doc.page_content
                score = weight * (1.0 / (self.k + rank))
                if key not in scores:
                    scores[key] = {"doc": doc, "score": 0.0}
                scores[key]["score"] += score

        sorted_docs = sorted(scores.values(), key=lambda x: -x["score"])
        return [item["doc"] for item in sorted_docs[:self.top_n]]

# ================== 4. 使用混合检索器 ==================
hybrid_retriever = HybridRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3],  # 向量检索权重更高
    mode="weighted_rrf", # 可选： "weighted" / "rrf" / "weighted_rrf"
    k=60,
    top_n=5,
)


# ================== 7. 测试检索效果 ==================
query = "什么是BM25算法？"

print("\n--- 仅使用向量检索的结果 ---")
vector_results = vector_retriever.invoke(query)
for i, doc in enumerate(vector_results):
    print(f"{i+1}. {doc.page_content}")

print("\n--- 仅使用BM25检索的结果 ---")
bm25_results = bm25_retriever.invoke(query)
for i, doc in enumerate(bm25_results):
    print(f"{i+1}. {doc.page_content}")

print("\n--- 使用混合检索的结果 (推荐) ---")
# 调用
docs = hybrid_retriever.invoke(query)
for d in docs:
    print(d.page_content, d.metadata)