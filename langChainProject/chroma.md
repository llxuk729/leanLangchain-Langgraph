### 1、文档或者数据 添加metadata['source_type']类型，可以方便chroma分类搜索

RecursiveCharacterTextSplitter切分后，也会继承metadata
```python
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


# 定义过滤条件：只查找 source_type 为 "pdf" 的文档
filter_criteria = {"source_type": "pdf"}

# 创建向量库（自动持久化）
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  #可以使用和day9_chroma_text相同的路径，都为HuggingFaceEmbeddings
)

# 语义搜索
results = vectorstore.similarity_search(
    "宝丰能源2025年第三季度的利润",
    k=3,
    filter=filter_criteria # 👈 应用过滤
)
```

### 2、如果embedding模型相同，可以使用同一个路径作为仓库

比如都用HuggingFaceEmbeddings

```python
# 创建向量库（自动持久化）
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  #可以使用和day9_chroma_text相同的路径，都为HuggingFaceEmbeddings
)

```

### 3、如果embedding模型不同，persist_directory文件夹最好不同
如果你希望所有数据都在同一个 persist_directory 下管理（例如为了方便备份），你可以使用 Chroma 的 集合（Collection） 概念来区分，但前提是你必须在查询时指定正确的集合。  

但是，LangChain 的 Chroma.from_documents 默认会创建一个默认集合。如果你混用模型，即使在同一目录下，也建议通过 collection_name 参数显式区分。
- text.py: persist_directory="./rag/db", collection_name="texts_openai"
- pdf.py: persist_directory="./rag/db", collection_name="pdfs_huggingface"

注意：虽然都在 ./rag/db 文件夹下，但 Chroma 内部会将它们视为两个完全隔离的表

| 方案 | 设置方式 | 优点 | 缺点 | 推荐度 |
| :--- | :--- | :--- | :--- | :--- |
| 物理隔离 | 不同的 `persist_directory` 文件夹 | 最安全，完全不会混淆，管理简单 | 占用磁盘稍多（元数据重复） | ⭐⭐⭐⭐⭐ |
| 逻辑隔离 | 相同的 `persist_directory` + 不同的 `collection_name` | 数据集中管理 | 代码稍微复杂，查询时必须指定 Collection | ⭐⭐⭐ |
| 错误做法 | 相同的路径 + 相同的集合名 | 无 | 数据污染，检索失效 | ❌ |

