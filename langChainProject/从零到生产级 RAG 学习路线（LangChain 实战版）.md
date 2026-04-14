# 从零到生产级 RAG 学习路线（LangChain 实战版）

> 适用人群：LangChain 初学者 / 想落地 RAG 项目的工程师  
> 目标：从“懂概念”到“能做生产级 RAG 系统”

---

## 一、整体路线图
第 1 阶段：RAG 基础认知  
第 2 阶段：LangChain + 向量库实战  
第 3 阶段：RAG 问答链 & Prompt 工程   
第 4 阶段：高级检索 & 重排序   
第 5 阶段：生产级 RAG（性能 / 稳定 / 评估）  
第 6 阶段：进阶方向（Agentic RAG / Graph RAG）  

---

## 二、分阶段详解

---

## ✅ 第 1 阶段：RAG 基础认知（1–3 天）

### 🎯 学习目标
- 理解 RAG 的核心思想
- 明确 RAG 与 Fine-tuning 的区别

### 📌 核心概念
- LLM 的局限性（幻觉 / 知识过期）
- Retrieval-Augmented Generation 的本质
- Embedding 与向量相似度
- Chunk（文本切片）

### ✅ 关键思考问题
- 为什么不直接微调模型？
- 为什么要用向量数据库？
- chunk size 太大会怎样？太小会怎样？

### 🛠 实践任务
- 使用 OpenAI Embedding API 将文本转为向量
- 手动计算两个向量的余弦相似度

---

## ✅ 第 2 阶段：LangChain + 向量库实战（3–7 天）

### 🎯 学习目标
- 能用 LangChain 构建最小可用 RAG

### 📌 技术栈
- LangChain
- Chroma / FAISS
- OpenAI / HuggingFace Embedding

### ✅ 必学模块
- Document Loader
- Text Splitter
- VectorStore
- Retriever

### 🛠 实践任务
PDF / TXT 文件  
↓  
切分成 chunk  
↓  
生成 embedding  
↓  
存入 Chroma  
↓  
用问题做相似度搜索  

### 📌 重点关注
- chunk_size 与 overlap 的设置
- embedding 模型选择（OpenAI / BGE / MiniLM）

---

## ✅ 第 3 阶段：RAG 问答链 & Prompt 工程（1 周）

### 🎯 学习目标
- 掌握 LangChain 的 RAG Chain
- 能通过 Prompt 控制回答质量

### 📌 核心 Chain
- RetrievalQA
- RetrievalQAWithSources
- ConversationalRetrievalChain

### 📌 Prompt 工程要点
- 如何写 system prompt
- 如何约束“只基于上下文回答”
- 如何处理“无答案”情况

### 🛠 实践任务
- 构建一个带「来源引用」的 RAG 问答系统
- 对比不同 prompt 模板的效果

---

## ✅ 第 4 阶段：高级检索 & 重排序（1–2 周）

### 🎯 学习目标
- 提升召回质量（相关性 > 数量）

### 📌 关键技术
- 混合检索（Vector + BM25）
- 重排序（CrossEncoder）
- 多路召回融合

### ✅ 常用工具
- LangChain EnsembleRetriever
- SentenceTransformers CrossEncoder
- Cohere / BGE Rerank

### 🛠 实践任务
- 对比：
  - Top-5 原始向量
  - Top-5 + 重排序
- 记录命中率变化

---

## ✅ 第 5 阶段：生产级 RAG（2–3 周）

### 🎯 学习目标
- 让 RAG 系统真正可用于线上环境

### 📌 工程重点
| 方向 | 内容 |
|---|---|
| 性能 | embedding 缓存、异步检索 |
| 稳定性 | 超时、重试、fallback |
| 评估 | 回答准确率 / 召回率 |
| 监控 | token 消耗、响应延迟 |
| 安全 | 输入校验、防 prompt 注入 |

### 📌 评估方法
- 人工评测
- RAGAS（自动化评估）
- 命中文档相关性评分

### 🛠 实践任务
- 为现有 RAG 增加：
  - 日志系统
  - token 统计
  - 异常兜底回答

---

## ✅ 第 6 阶段：进阶方向（长期）

### 🎯 学习目标
- 从“问答系统”升级为“智能检索系统”

### 📌 可选方向
- **Agentic RAG**
  - LLM 自主决定是否需要检索
- **Graph RAG**
  - 引入知识图谱
- **Multi-modal RAG**
  - 图文混合检索
- **Self-RAG**
  - 模型自我反思检索结果

---

## 三、推荐学习资源

### 📘 官方文档
- LangChain 官方文档
- Chroma / FAISS 文档

### 📦 GitHub 项目
- LangChain-Chatchat
- Local RAG with LlamaIndex
- RAGAS（评估工具）

### 📺 视频 / 课程
- LangChain 官方 YouTube
- B 站 / 知乎 RAG 实战教程

---

## 四、最短可用路径（1 周速成）
Day 1：LangChain + Chroma  
Day 2：TextSplitter + Embedding  
Day 3：RetrievalQA  
Day 4：Prompt 优化  
Day 5：重排序  
Day 6：多轮对话  
Day 7：简单评估  

---

## 五、下一步建议

你可以选择一条继续深入：
1. 按阶段逐步学习，每阶段配套代码练习  
2. 直接做一个真实项目（如 PDF 知识库问答）  
3. 重点突破某一方向（Prompt / 检索 / 评估）

---

> ✅ 本文档可作为长期学习大纲  
> ✅ 建议配合代码仓库同步实践  
> ✅ 持续迭代自己的 RAG 项目