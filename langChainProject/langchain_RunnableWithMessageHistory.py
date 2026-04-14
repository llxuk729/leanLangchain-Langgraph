from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.utils import ConfigurableFieldSpec
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import  RunnableLambda


# 1. 创建基础组件
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是助手。历史：{history}"),
    ("human", "{input}")
])

llm = ChatOpenAI(model="gpt-3.5-turbo")

# 2. 基础链（需要history和input）
def prepare_messages(inputs):
    return {
        "history": inputs.get("history", ""),
        "input": inputs["input"]
    }

base_chain = RunnableLambda(prepare_messages) | prompt | llm | StrOutputParser()

# 存储所有会话
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    # 将历史转换为字符串
    history_text = "\n".join([f"{m.type}: {m.content}" for m in store[session_id].messages])
    return history_text

# 配置历史工厂
history_factory_config = [
    ConfigurableFieldSpec(
        id="session_id",
        annotation=str,
        name="Session ID",
        description="会话ID",
    ),
    ConfigurableFieldSpec(
        id="user_id",
        annotation=str,
        name="User ID",
        description="用户ID",
    ),
]

# 包装成带历史的链
chain = RunnableWithMessageHistory(
    base_chain,                    # 基础Runnable
    get_session_history,           # 获取历史记录的函数
    input_messages_key="question", # 输入中哪个字段是问题
    history_messages_key="chat_history",  # 历史记录注入到哪个字段
    history_factory_config=history_factory_config
)

# RunnableWithMessageHistory(
#     runnable,                    # 要包装的Runnable对象
#     get_session_history,         # 函数: session_id -> ChatMessageHistory
#     input_messages_key=None,     # 输入中消息字段名（如"question"）
#     output_messages_key=None,    # 输出中消息字段名（可选）
#     history_messages_key=None,   # 历史记录注入的目标字段名
#     history_factory_config=None  # 高级配置，如限制历史长度
# )

# 使用
config = {"configurable": {"session_id": "user_001"}}

print(chain.invoke({"input": "你好"}, config=config))
print(chain.invoke({"input": "我刚才说了什么？"}, config=config))