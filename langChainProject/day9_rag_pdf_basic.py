import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyMuPDFLoader("rag/documents/宝丰2025s3.pdf")
documents = loader.load()

# 2. 遍历并追加 source_type 字段,在后续查询时就可以通过元数据过滤器来限定搜索范围
for doc in documents:
    doc.metadata['source_type'] = 'pdf' # 👈 直接在原有的 metadata 字典中追加

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", ".", "!"]
)

chunks = text_splitter.split_documents(documents)

print(f"=== 分割后的文档片段数量：{len(chunks)} ===")
for i, text in enumerate(chunks):
    print(f"\n片段 {i+1}:")
    print(text.page_content[:20] + ".../end")

from langchain_huggingface import  HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
model_name="BAAI/bge-large-zh-v1.5",
    model_kwargs={'device': 'cpu'},  # 如果有 GPU，改为 'cuda'
    encode_kwargs={
        'normalize_embeddings': True,  # BGE 模型推荐归一化
        'batch_size': 32  # 批量处理大小
    }
)
# 测试嵌入是否正常
test_vector = embeddings.embed_query("hello world")
print(f"向量维度： {len(test_vector)}")

from langchain_chroma import Chroma

# 创建向量库（自动持久化）
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  #可以使用和day9_chroma_text相同的路径，都为HuggingFaceEmbeddings
)

# # 加载已有向量库
# vectorstore = Chroma(
#     persist_directory="./rag/vector_store",
#     embedding_function=embeddings
# )

# 定义过滤条件：只查找 source_type 为 "pdf" 的文档
filter_criteria = {"source_type": "pdf"}

# 语义搜索
results = vectorstore.similarity_search(
    "宝丰能源2025年第三季度的利润",
    k=3,
    filter=filter_criteria # 👈 应用过滤
)

for doc in results:
    print('---搜索结果---\n')
    print(doc.page_content)
    print("-" * 50)

# 带分数的搜索（可评估相关性）
# results_with_scores = vectorstore.similarity_search_with_score(
#     "宝丰能源2025年第三季度的利润",
#     k=3
# )

