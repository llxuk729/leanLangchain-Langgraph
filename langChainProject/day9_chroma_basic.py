import os
# 关键：必须在导入 SentenceTransformer 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_chroma import  Chroma

loader = PyMuPDFLoader("rag/document/宝丰2025s3.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 每块大小（字符数）
    chunk_overlap=50,  # 块间重叠，保持上下文连贯
    separators=["\n\n", "\n", "。", ".", "!"]  # 优先在句子边界切分
)
chunks = text_splitter.split_documents(documents)

print("[bold blue] 🚀正在加载本地Embedding模型...[/bold blue]")
# 模型会自动下载到本地（首次约1.2GB），你的CPU运行非常流畅
# 如果下载慢，可以替换镜像源
try:
    embeddings_model = SentenceTransformer("BAAI/bge-large-zh-v1.5", device="cpu")

    print("[green]✅Embeddings model loaded.[/green]")
except Exception as e:
    print(f"[red]❌模型加载失败:{e}[/red]")
    exit(1)



test_vector = embeddings_model.encode("hello world")
print(f"向量维度：{len(test_vector)}")
print(f"向量类型: {type(test_vector)}")

# 批量编码
sentences = ["Hello World", "你好，世界", "This is a test"]
vectors = embeddings_model.encode(sentences)
print(f"批量编码形状：{vectors.shape}")
