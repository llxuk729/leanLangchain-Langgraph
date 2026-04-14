# 异步流式输出 (现代 Web 后端必备)

# 学习 astream()。这在 FastAPI 或 Flask 等 Web 后端中至关重要，因为它不会阻塞主线程，允许服务器在处理一个请求的同时接收其他请求。
import  asyncio
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

# from day4_stream_sync import question

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个科普助手"),
    ("human", "{question}")
])

chain = prompt | llm

async def main():
    question = "量子纠缠是什么? 请用通俗的比喻解释。"

    print(f"用户提问： {question} \n")
    print("AI回答（异步流式）: ", end="", flush=True)

    # 使用astream()方法
    # 注意这里需要'async for'
    try:
        async for chunk in chain.astream({"question": question}):
            if chunk.content:
                print(chunk.content, end="", flush=True)

        print("\n\n ✅ 异步生成完毕！")

    except Exception as e:
        print(f"\n ❌发生错误： {e} \n")

# 运行异步入口
# 在 Python 3.7+ 中，使用 asyncio.run() 启动顶层异步函数
if __name__ == "__main__":
    asyncio.run(main())