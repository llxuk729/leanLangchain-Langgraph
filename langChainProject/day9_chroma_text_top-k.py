# 使用TextLoader对txt文档进行切片
# RecursiveCharacterTextSplitter(
#     chunk_size=100,
#     chunk_overlap=20
# )
# chunk_size 和 chunk_overlap 的含义
# 1. chunk_size（片段大小）
# 表示每个文本片段的最大字符数
# chunk_size=500 = 每个片段最多 500 个字符
# chunk_size=10 = 每个片段最多 10 个字符（会切得很碎）
# 2. chunk_overlap（重叠部分）
# 表示相邻片段之间重复的字符数
# chunk_overlap=50 = 相邻片段有 50 个字符是重复的
# 目的：保持上下文连贯性，避免重要信息被切断
#
# 推荐配置
# 测试用 - 分成较多片段
# chunk_size=100, chunk_overlap=20
#
# # 实际使用 - 适中
# chunk_size=300-500, chunk_overlap=50-100
#
# # 长文档 - 保持完整性
# chunk_size=1000-2000, chunk_overlap=200

import os
# 关键：必须在导入 SentenceTransformer 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import  Chroma
from langchain_huggingface import HuggingFaceEmbeddings

print("[bold blue] 🚀正在加载本地Embedding模型...[/bold blue]")
# 模型会自动下载到本地（首次约1.2GB），你的CPU运行非常流畅
# 如果下载慢，可以替换镜像源
try:
    embeddings_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-zh-v1.5",
        model_kwargs={'device': 'cpu'},  # 如果有 GPU，改为 'cuda'
        encode_kwargs={
            'normalize_embeddings': True,  # BGE 模型推荐归一化
            'batch_size': 32  # 批量处理大小
        }
    )
    print("[green]✅Embeddings model loaded.[/green]")
except Exception as e:
    print(f"[red]❌模型加载失败:{e}[/red]")
    exit(1)

test_text = "这是一个测试句子"
test_vector = embeddings_model.embed_query(test_text)

print(f"向量维度：{len(test_vector)}")
print(f"向量类型: {type(test_vector)}")


loader = TextLoader("rag/documents/test1.txt", encoding="utf-8")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)

print(f"=== 分割后的文档片段数量：{len(chunks)} ===")
for i, text in enumerate(chunks):
    print(f"\n片段 {i+1}:")
    print(text.page_content[:20] + ".../end")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory="./chroma_db"
)


# 检索, k返回的检索结果个数
results = vectorstore.similarity_search("Python是什么", k=2)
for doc in results:
    print('---搜索结果---\n')
    print(doc.page_content)
    print("-" * 50)
