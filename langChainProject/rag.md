
rag学习

1. 使用向量数据库：替换简单的列表存储，使用 Chroma、FAISS 或 Qdrant 等向量数据库
2. 检索优化：添加 Top-K 检索，而不是只取最佳匹配
3. RAG 增强：实现 Re-ranking、HyDE（假设性文档嵌入） 等高级检索技术
4. 流式输出：使用 stream 方法实现打字机效果
5. 对话记忆：添加对话历史管理

| 进阶方向 | 说明                            |
| :--- |:------------------------------|
| 多轮 RAG | ConversationalRetrievalChain  |
|混合检索|向量 + 关键词|
| 重排序|CrossEncoder|
|自查询|Self-Query Retriever|
| Agentic RAG | 让 LLM 决定要不要检索|  

```commandline
Retriever
├── 向量检索（Dense Retrieval）
│   ├── Chroma / FAISS / Milvus
│   └── Embedding 模型选择
├── 稀疏检索（Sparse Retrieval）
│   └── BM25
├── 混合检索（Hybrid Retrieval）
│   └── EnsembleRetriever
└── 参数与策略
    ├── k / score_threshold
    ├── chunk_size / overlap
    └── 过滤条件（metadata filter）
```

1️⃣ 向量检索（最常用）  
✅ 原理一句话  
把问题和文档都变成向量，找“距离最近”的
```commandline
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)
```
✅ 常见参数  

| 参数 | 作用|
| -- | -- |
|k |返回几个文档|
|score_threshold|相似度阈值|
|filter|metadata 过滤|  

✅ 什么时候用它？  
语义问题（“什么是 RAG？”）  
非关键词匹配场景  

2️⃣ BM25（很多人忽略，但很重要）  
✅ 原理一句话  
基于词频 + 逆文档频率的关键字匹配

✅ 特点  
✅ 精确匹配强  
❌ 不懂语义   

```commandline
from langchain.retrievers import BM25Retriever

bm25_retriever = BM25Retriever.from_documents(docs)
```
✅ 什么时候用它？  
编号 / 条款 / 专有名词  
“第 3.2 条规定了什么？”  

3️⃣ 混合检索（生产必用）  
✅ 核心思想  
向量 + BM25 同时查，再融合结果  
```commandline
from langchain.retrievers import EnsembleRetriever

ensemble = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3]
)
```
✅ 权重经验值  

| 场景 | 权重|
| -- | -- |
| 语义为主 | [0.7, 0.3]|
|条款/法规|[0.4, 0.6]| 

4️⃣ 自查询检索（Self-Query Retriever）

✅ 适合场景  
用户问：  
“2023 年之后发布的关于 RAG 的论文”  
👉 需要 解析条件 + 过滤 metadata  

✅ 核心能力  
从自然语言中提取：  
查询内容  
过滤条件  

### 四、Retriever 的 3 个“致命细节”  
⚠️ 1️⃣ chunk 设置不对，retriever 永远不准  
经验值（通用）

| 类型 | chunk_size | overlap |
|--|--|--|
|通用文档 |500–800|50–100|
|法律/合同|300–500|30–50|
|代码 | 200–400|20–40|  


📌 chunk 太大：召回噪音多  
📌 chunk 太小：上下文断裂  

⚠️ 2️⃣ embedding 模型比你想的重要

⚠️ 3️⃣ 只看 top-k 是不够的  
你一定要关注：  
相似度分数分布  
是否有“伪相关文档”  
是否漏掉关键信息  



### chroma向量数据库similarity_search， as_retriever的区别和作用

使用方式
```commandline
# 创建检索器
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}  # 检索时返回3个文档块
)
# 构建问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True  # 返回引用来源
)

# 执行查询
result = qa_chain.invoke({"query": "文档中提到了什么重要信息？"})


# similarity_search
vectorstore.similarity_search(
    "宝丰能源2025年第三季度的利润",
    k=3,
    filter=filter_criteria # 👈 应用过滤
)
```
| 特性 | `similarity_search` | `as_retriever` |
| :--- | :--- | :--- |
| 定位 | 底层方法：直接执行搜索动作 | 工厂方法：创建一个检索器对象 |
| 返回类型 | `List[Document]` (数据本身) | `VectorStoreRetriever` (对象/工具) |
| 主要场景 | 调试、查看原始数据、非 LLM 场景 | 构建 RAG 链、Agent、需要标准接口的场景 |
| 灵活性 | 每次调用可传不同的 `k` 或 `filter` | 参数通常在初始化时固定（通过 `search_kwargs`） |
| 能否直接进 LLM | 不能直接喂给 Chain，需手动处理 | 可以，它是 LangChain 组件的标准积木 |<websource>source_group_web_4</websource>

进阶：如何在 as_retriever 中实现过滤？  
你在问题中提到了 filter。在 similarity_search 中可以直接传 filter 参数，但在 as_retriever 中，通常需要通过 search_kwargs 来传递，或者使用更高级的 SelfQueryRetriever。

```commandline
# 假设你想过滤 source 为 "report_2025" 的文档
filter_criteria = {"source": "report_2025"}

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3,
        "filter": filter_criteria  # 👈 在这里传入过滤条件
    }
)
```