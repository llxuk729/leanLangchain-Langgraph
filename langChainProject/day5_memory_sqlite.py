# 持久化存储
# 构建多轮对话链
# BaseChatMessageHistory

import os
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# from day2_chain import response

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)

# ==========================================
# 2. 定义“记忆工厂”函数
# ==========================================
# 这是RunnableWithMessageHistory推荐的使用方式
# 它接受session_id 并返回一个实现了BaseChatMessageHistory接口的对象


def get_session_history(session_id:str):
    # 这里我们使用SQLite， 它会自动在当前目录创建sqlite.db
    # 实际生产中，这里可能会根据session_id 路由到不同的数据库连接

    from sqlalchemy import create_engine

    engine = create_engine("sqlite:///chat_history.db", connect_args={'check_same_thread': False})
    return SQLChatMessageHistory(
        session_id=session_id,
        connection=engine,
    )

# ==========================================
# 3. 构建提示词模板 (Prompt Template)
# ==========================================
# 我们需要显式地告诉模型，这里有一个位置是留给历史消息的
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的AI助手, 名字叫 DeepSeek Assistant。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

if __name__ == "__main__":
    config = { "configurable": {"session_id": "user_001"}}

    print("🤖 DeepSeek: 对话开始（记忆已连接 SQLite）。输入 'exit' 退出。")

    while True:
        user_input = input("\n 你：")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("deepseek: 再见！")
            break

        response = chain_with_memory.invoke(
            {"input": user_input},
            config=config
        )

        print(f"deepseek: {response}")