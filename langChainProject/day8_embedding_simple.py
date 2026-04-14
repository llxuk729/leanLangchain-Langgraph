import os
# 关键：必须在导入 SentenceTransformer 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import track
import torch
from langchain_core.prompts import  ChatPromptTemplate

load_dotenv()

console = Console()

from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")




console.print("[bold blue] 🚀正在加载本地Embedding模型...[/bold blue]")
# 模型会自动下载到本地（首次约1.2GB），你的CPU运行非常流畅
# 如果下载慢，可以替换镜像源
try:
    embeddings_model = SentenceTransformer("BAAI/bge-large-zh-v1.5", device="cpu")
    console.print("[green]✅Embeddings model loaded.[/green]")
except Exception as e:
    console.print(f"[red]❌模型加载失败:{e}[/red]")
    exit(1)

llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0.3,
    max_tokens=500
)

# =================2. 准备数据=================
raw_text = """
RAG（检索增强生成）是一种通过结合检索机制与生成模型来提升大语言模型效果的技术。
它允许模型在处理用户请求时，先从外部知识库中检索相关信息，再基于这些信息生成回答。
Embedding 是 RAG 的核心技术之一，它将文本转换为高维向量。
向量数据库用于存储这些向量，以便进行快速的相似度搜索。
余弦相似度是衡量两个向量之间相似程度的常用指标，值越接近 1 表示越相似。
DeepSeek 是一个高性能的大语言模型，但它本身不提供 Embedding 服务，需要配合其他模型使用。
"""

console.print("[bold green]📚 文本预处理与切分...[/bold green]")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n\n", "\n", "。", "，", " ", ""]
)
docs = text_splitter.create_documents([raw_text])
doc_texts = [doc.page_content for doc in docs]

console.print(f"   📄 切分成 {len(doc_texts)} 个文本块")

# ---------文本向量化 ----------------
console.print("[bold yellow]🔢 正在将文本转换为向量...[/bold yellow]")
try:
    doc_vectors = embeddings_model.encode(
        doc_texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    query_vector = embeddings_model.encode(
        ["什么是 RAG？"],
        normalize_embeddings=True
    )[0]  # 这里得到的是 (1024,) 的一维数组

    console.print("[green]✅ 向量化完成[/green]")
except Exception as e:
    console.print(f"[red]❌ 向量化失败: {e}[/red]")
    exit(1)

# =================4. 计算余弦相似度=================
console.print("[bold magenta]🧮 正在计算余弦相似度...[/bold magenta]")

# 使用矩阵乘法直接计算所有相似度
# doc_vectors: (3, 1024), query_vector: (1024,)
# 使用 np.dot 时，会自动处理维度
scores = np.dot(doc_vectors, query_vector)  # (3, 1024) dot (1024,) = (3,)

# 确保是 Python float 类型
scores_list = [float(score) for score in scores]

# 显示每个片段的相似度
for i, score in enumerate(scores_list):
    preview = doc_texts[i][:30] + "..." if len(doc_texts[i]) > 30 else doc_texts[i]
    console.print(f"   片段 {i+1}: 得分 {score:.4f} - {preview}")

# 找出最佳匹配
best_score_idx = int(np.argmax(scores))
best_doc_text = doc_texts[best_score_idx]
best_score = scores_list[best_score_idx]

console.print(f"\n[bold green]🔍 最佳匹配 (得分: {best_score:.4f}):[/bold green]")
console.print(f"   {best_doc_text}")

# 检查相似度是否足够高
if best_score < 0.5:
    console.print("[yellow]⚠️ 警告: 匹配度较低，回答可能不准确[/yellow]")

# =================5. 生成回答=================
console.print("\n[bold cyan]🤖 正在生成回答...[/bold cyan]")

prompt_template = """
你是一个智能助手。请根据以下参考信息回答用户的问题。
如果参考信息中没有答案，请说明你不知道。

参考信息：
{context}

用户问题：
{question}

回答：
"""

prompt = ChatPromptTemplate.from_template(prompt_template)
chain = prompt | llm

try:
    response = chain.invoke({
        "context": best_doc_text,
        "question": "什么是 RAG？"
    })

    console.print(Panel(
        Markdown(response.content),
        title="DeepSeek 回答",
        border_style="green"
    ))
except Exception as e:
    console.print(f"[red]❌ API调用失败: {e}[/red]")

# =================6. 可选：展示所有匹配结果=================
console.print("\n[bold]📊 相似度排名:[/bold]")
sorted_indices = np.argsort(scores)[::-1]  # 降序排序
for i, idx in enumerate(sorted_indices[:3]):  # 展示前3个
    console.print(f"   {i+1}. 得分 {scores[idx]:.4f}: {doc_texts[idx][:50]}...")