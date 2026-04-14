import os
# 关键：必须在导入 SentenceTransformer 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import torch

load_dotenv()

# os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")

# llm = ChatOpenAI(
#     model="deepseek-chat",
#     base_url=os.getenv("DEEPSEEK_BASE_URL"),
#     temperature=0.7
# )
# 模型会自动下载到本地（首次约1.2GB），你的CPU运行非常流畅
# 如果下载慢，可以替换镜像源
model = SentenceTransformer("BAAI/bge-large-zh-v1.5", device="cpu")

sentences = [
    "如果用python写代码？",
    "python 是一种高级编程语言。"
]

# 生成向量
embeddings = model.encode(sentences)

# response = llm.invoke("你好")
# print(response.content)

# 查看结果
print(f"向量维度: {len(embeddings[0])}")  # 输出: 1024
print(f"第一个句子的向量前5个值: {embeddings[0][:5]}")