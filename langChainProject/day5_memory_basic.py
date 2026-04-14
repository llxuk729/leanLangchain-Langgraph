# 记忆机制 (Memory)
# 目标：让无状态的 DeepSeek 记住上下文，实现多轮对话
# 学习 RunnableWithMessageHistory。
# 使用 InMemoryChatMessageHistory (内存版，重启即失)

import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import  ChatDeepSeek
from langchain_core.messages import HumanMessage,AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from dotenv import load_dotenv
load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的编程助手，名叫LangBot。请根据对话历史回答用户的问题。"),
    ("human", "{input}")
])

chain = prompt | llm

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# history_messages_key="history"# (可选) 如果 prompt 里显式需要 history 字段才配，通常默认行为即可
# 移除 history_messages_key，让 LangChain 自动处理消息注入
chat_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history=get_session_history,
    input_messages_key="input",# 告诉它哪个字段是用户的输入

)

# ---- 开始模拟多轮对话 ----
session_id = "user_123" #模拟一个用户ID

print("--- 第一轮对话 ---")
response1 = chat_with_memory.invoke(
    {"input": "你好，我叫小明， 我在学习 LangChain"},
    config={"configurable": {"session_id": session_id}}
)

print(f"AI: {response1.content}")

print("\n--- 第二轮对话（测试记忆）---")
response2 = chat_with_memory.invoke(
    {"input": "请告诉我，我叫什么名字？我正在学习什么技术？"}, # 问得更具体一点
    config={"configurable": {"session_id": session_id}}
)
print(f"AI: {response2.content}")

print("\n--- 第三轮对话（开启新对话，测试隔离） ---")
new_session_id = "user_456"
response3 = chat_with_memory.invoke(
    {"input": "我叫什么名字？"},
    config={"configurable": {"session_id": new_session_id}}
)

print(f"AI: {response3.content}（因为它不认识新会话的你）")

# 查看内存中存储的历史记录（调试用）
print("\n --- 查看 user_123的历史记录 ---")
history = get_session_history(session_id)

if not history.messages:
    print("❌ 错误：历史记录是空的！说明记忆没存进去。")
else:
    print(f"✅ 成功：历史记录包含 {len(history.messages)} 条消息：")
    for i, msg in enumerate(history.messages):
        print(f"[{i}] {msg.type}: {msg.content[:50]}...")