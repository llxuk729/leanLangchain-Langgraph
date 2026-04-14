# 构建rag链， 使用向量检索器，并结合llm一起，列出两种重要的检索器
# 方法一，使用as_retriever，数据可以直接给create_retrieval_chain使用

## 方法二， 使用similarity_search
# 【核心步骤】使用 RunnableLambda 包装 similarity_search
# 把 "vectorstore.similarity_search" 变成了一个标准的 Retriever 对象

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.embeddings.base import Embeddings
from typing import  List
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

from langchain_core.runnables import RunnableLambda

load_dotenv()
os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")

embeddings_model = SentenceTransformer("BAAI/bge-large-zh-v1.5", device="cpu")

# 创建包装器，让 SentenceTransformer 适配 LangChain
class SentenceTransformerWrapper(Embeddings):
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()
# 加载文档
loader = TextLoader("rag/documents/test1.txt", encoding="utf-8")
documents = loader.load()

# 分块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)
# 创建包装器
embeddings = SentenceTransformerWrapper(embeddings_model)

# 创建向量库
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./rag/vector_store"
)

print(f"成功创建向量库，包含 {len(chunks)} 个文档块")

# 6. 创建检索器
# 方法一，使用as_retriever，数据可以直接给create_retrieval_chain使用
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

## 方法二， 使用similarity_search
# 【核心步骤】使用 RunnableLambda 包装 similarity_search
# 这行代码把 "vectorstore.similarity_search" 变成了一个标准的 Retriever 对象
# retriever = RunnableLambda(vectorstore.similarity_search)

# 7. ✅ 使用 v1 的新 API 创建 RAG 链
llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0
)

prompt = ChatPromptTemplate.from_template(
    """你是一个有帮助的助手。请根据以下上下文回答问题。
如果无法从上下文中找到答案，请直接说不知道，不要编造。

上下文：
{context}

问题：{input}

答案："""
)

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 8. 执行查询
result = rag_chain.invoke({"input": "文档中提到了什么重要信息？"})
print(result["answer"])