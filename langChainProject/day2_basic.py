from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv()

#初始化模型（使用deepseek-chat 或deepseek-reasoner）
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.7
)

template = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译助手，将用户输入翻译成 {target_lang}。"),
    ("human", "{text}")
])

inputs_1 = {"target_lang": "法语", "text": "你好，世界！"}
inputs_2 = {"target_lang": "日语", "text": "LangChain 非常强大。"}


print("---场景1: 翻译成法语 ---")
prompt_1 = template.invoke(inputs_1)
# print(prompt_1)

#发送给模型
response_1 = llm.invoke(prompt_1)
print(f"原文：{inputs_1['text']}")
print(f"原文:{response_1.content}\n")

print("---场景 2：翻译成日语 ---")
response_2 = llm.invoke(template.invoke(inputs_2))
print(f"原文：{inputs_2['text']}")
print(f"原文：{response_2.content}")