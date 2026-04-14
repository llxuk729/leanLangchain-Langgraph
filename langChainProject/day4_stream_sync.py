# 同步流式输出 (打字机效果)
import time

# 在命令行中模拟“打字机”效果，字一个个蹦出来。这是最基础的流式用法
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个幽默的助手。请用简短有趣的语言回答。"),
    ("human", "{question}"),
])

chain = prompt | llm

question = "为什么程序员总是分不清万圣节和圣诞节？"

print(f"用户提问：{question} \n")

print(f"AI回答：", end="", flush=True) # end="" 防止换行，flush=True 强制立即输出

# # 3. 使用 stream() 方法
# stream() 返回一个生成器 (Generator)，每次只 yield 一个 chunk (片段)
try:
    for chunk in chain.stream({"question": question}):
        # chunk 是一个AIMessageChunk对象
    # .content属性包含当前的文本片段
        if chunk.content:
            time.sleep(0.01)

            print(chunk.content, end="", flush=True)

    print(f"\n\n✅ 生成完毕")



except Exception as e:
    print(f"\n ❌发生错误： {e} \n")
