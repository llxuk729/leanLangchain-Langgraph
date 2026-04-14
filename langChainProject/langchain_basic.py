from langchain_core.runnables import  RunnableLambda


# RunnableLambda
# 将普通Python函数转换为LangChain的可运行对象，使其能参与链式调用（使用 | 操作符）
def add_one(x):
    return x + 1

runnable_add = RunnableLambda(add_one)

result = runnable_add.invoke(5)

print(result)

# 例子2
result2 = (RunnableLambda(lambda x: x * 2)
          | RunnableLambda(lambda x: x + 3)
          | RunnableLambda(lambda x: f"结果是： {x}")).invoke(5)

print(result2)

# 实际应用
# def retrieve_context(inputs):
#     """检索相关文档"""
#     question = inputs["question"]
#     docs = retriever.invoke(question)
#     context = "\n\n".join([doc.page_content for doc in docs])
#     return {
#         "context": context,
#         "question": question
#     }
#
# def format_response(output):
#     """格式化输出"""
#     return f"🤖 回答: {output}\n---\n可信度: 高"
#
# # 构建链
# rag_chain = (
#     RunnableLambda(retrieve_context)  # 函数1
#     | prompt                         # 函数2
#     | llm                           # 函数3
#     | RunnableLambda(format_response) # 函数4
# )
#
# result = rag_chain.invoke({"question": "年假多少天？"})

class CounterRunnable:
    def __init__(self):
        self.count = 0

    def __call__(self, x):
        self.count += 1
        return f"第{self.count}次调用： {x}"

counter = CounterRunnable()
runnable = RunnableLambda(counter)

print(runnable.invoke("你好"))
print(runnable.invoke("世界"))

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

history = ChatMessageHistory()

history.add_user_message("公司年假是多少天？")
history.add_ai_message("工作满1年10天，满3年15天")
history.add_user_message("那我工作两年呢")
history.add_ai_message("工作两年可享受10天年假")

print(history.messages)

last_2 = history.messages[-2:]

history.clear()

print(len(history.messages))



# 场景1：单用户多会话管理
user_sessions = {}


def get_user_history(user_id):
    if user_id not in user_sessions:
        user_sessions[user_id] = ChatMessageHistory()
    return user_sessions[user_id]


# 用户1的对话
history1 = get_user_history("user_001")
history1.add_user_message("年假政策")
history1.add_ai_message("10天")

# 用户2的对话（独立）
history2 = get_user_history("user_002")
history2.add_user_message("加班费")
history2.add_ai_message("1.5倍")


# 场景2：限制历史长度
class LimitedChatHistory(ChatMessageHistory):
    def __init__(self, max_length=10):
        super().__init__()
        self.max_length = max_length

    def add_message(self, message):
        super().add_message(message)
        # 保留最近max_length条消息
        if len(self.messages) > self.max_length:
            self.messages = self.messages[-self.max_length:]


history = LimitedChatHistory(max_length=4)