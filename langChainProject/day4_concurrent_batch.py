# 高并发批处理 (同时处理多个请求)

# 演示异步的真正威力——并发。我们将同时向 DeepSeek 发送 3 个问题，总耗时将接近“最慢的那个问题的耗时”，而不是“3 个问题耗时之和”


import asyncio
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import  ChatDeepSeek
from dotenv import load_dotenv
load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
prompt = ChatPromptTemplate.from_messages([
    ("system", "请用一句话回答"),
    ("human", "{question}"),
])

chain = prompt | llm

async def ask_question(q_id, question):
    """单个异步任务：提问并打印结果"""
    start_time = time.time()
    print(f"[\u23f1️ Task {q_id}] 开始提问: {question[:20]}...")

    full_response = ""

    # 这里我们使用ainvoke来获取完整结果，延时并发等待
    # 如果想看并发流式，也可以用astream，但为了清晰展示并发时间，这里用ainvoke

    try:
        response = await chain.ainvoke({"question": question})
        full_response = response.content

        end_time = time.time()
        duration = end_time - start_time
        print(f"[\u2705 Task {q_id}] 完成（耗时：{duration:.2f}s）: {full_response} \n")
        return full_response
    except Exception as e:
        print(f"[\u274c Task {q_id}] 失败： {e}")
        return None

async def main():
    questions = [
        "地球是圆的吗？",
        "python是谁发明的",
        "光速是多少？"
    ]

    print("🚀 开始并发执行 3 个任务...\n")
    start_total = time.time()

    # 1. 创建任务列表
    # asyncio.gather 会并发执行所有传入的 coroutine
    tasks = [ask_question(i + 1, q) for i, q in enumerate(questions)]

    # 2. 等待所有任务完成 , 并发任务的关键
    results = await asyncio.gather(*tasks)

    end_total = time.time()
    total_duration = end_total - start_total

    print("-" * 30)
    print(f"📊 总结:")
    print(f"   任务数量: {len(questions)}")
    print(f"   总耗时: {total_duration:.2f} 秒")
    print(f"   平均每个任务耗时: {total_duration / len(questions):.2f} 秒")
    print(
        f"\n💡 结论: 如果串行执行，总耗时应该是各任务之和 (约 6-9 秒)。\n   现在并发执行，总耗时接近单次请求耗时 (约 2-3 秒)，效率提升了 {len(questions)} 倍！")


if __name__ == "__main__":
    asyncio.run(main())