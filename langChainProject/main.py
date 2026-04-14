from langchain_deepseek import  ChatDeepSeek
from dotenv import load_dotenv
import  os

load_dotenv()

#初始化模型（使用deepseek-chat 或deepseek-reasoner）
# llm = ChatDeepSeek(
#     model="deepseek-chat",
#     temperature=0.7
# )
#
# response = llm.invoke("你好，我是 LangChain 初学者，请用一句话介绍你自己。")
#
# print(response.content)
