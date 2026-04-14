# 持久化与检查点：只需在父图编译时传入checkpointer，子图状态会自动获得命名空间隔离的持久化能力，实现多轮对话的独立记忆
from typing import List, Annotated
from langgraph.graph import StateGraph, START, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict
from langchain_core.messages import AIMessage, HumanMessage


# --- 1. 定义状态 ---
# 子图状态：每个对话会话的独立记忆
class ConversationState(TypedDict):
    messages: Annotated[List, add_messages]
    user_id: str

# 父图状态：可以包含一些全局信息，这里简化为只包含子图调用所需字段
class ParentState(TypedDict):
    session_id: str
    user_input: str
 # 注意：父图不一定需要包含 messages，子图有自己的 messages 状态

class FullParentState(ParentState):
    last_response: str


# --- 2. 构建子图 ---
def respond_node(state: ConversationState):
    """响应节点，模拟 LLM 回复"""
    # 获取最后一条用户消息
    last_message = state["messages"][-1]
    user_text = last_message.content if hasattr(last_message, 'content') else str(last_message)

    # 简单模拟回复
    response = f"Echo: {user_text}"

    # 返回 AIMessage 对象（推荐方式）
    return {"messages": [AIMessage(content=response)]}

    # 或者使用元组方式（会自动转换）
    # return {"messages": [("assistant", response)]}


# 构建子图
subgraph_builder = StateGraph(ConversationState)
subgraph_builder.add_node("respond", respond_node)
subgraph_builder.add_edge(START, "respond")
conversation_agent = subgraph_builder.compile()


# --- 3. 构建父图 ---
def call_agent(state: FullParentState):
    """包装函数，将父图输入映射到子图，并调用子图"""
    # 关键：每次调用时，根据 session_id 构建子图的初始状态
    # 子图的状态（包括 messages）会被检查点自动恢复，我们只需要提供新输入
    # 创建用户消息（使用 HumanMessage 对象）
    user_message = HumanMessage(content=state["user_input"])

    # 子图的初始状态
    initial_state = ConversationState(
        messages=[user_message],  # 直接使用消息对象
        user_id=state["session_id"]
    )

    # 调用子图
    final_state = conversation_agent.invoke(initial_state)

    # ✅ 修正：使用 .content 属性访问消息内容
    last_response = final_state["messages"][-1].content if final_state["messages"] else ""

    return {"last_response": last_response}


# 构建父图
parent_builder = StateGraph(FullParentState)
parent_builder.add_node("call_agent", call_agent)
parent_builder.add_edge(START, "call_agent")

# 创建检查点
checkpointer = InMemorySaver()
parent_graph = parent_builder.compile(checkpointer=checkpointer)

# --- 4. 模拟多轮对话 ---
# 配置：thread_id 是顶级命名空间，子图会在此基础上扩展
config_alice = {"configurable": {"thread_id": "alice_session"}}
config_bob = {"configurable": {"thread_id": "bob_session"}}

# 用户 Alice 的第一轮
result1 = parent_graph.invoke(
    {"session_id": "alice_session", "user_input": "Hello, I'm Alice"},
    config=config_alice
)

print(f"Alice 第1轮回复: {result1['last_response']}")

# 用户 Bob 的第一轮
result2 = parent_graph.invoke(
    {"session_id": "bob_session", "user_input": "Hi, I'm Bob"},
    config=config_bob
)
print(f"Bob 第1轮回复: {result2['last_response']}")

# 用户 Alice 的第二轮（此时会自动恢复她上一轮的 messages）
result3 = parent_graph.invoke(
    {"session_id": "alice_session", "user_input": "What did I just say?"},
    config=config_alice
)
print(f"Alice 第2轮回复: {result3['last_response']}")
# 输出应类似： "Echo: What did I just say?"
# 但实际子图内部 messages 包含了历史，因为我们的 respond 节点很简单，
# 如果你增强 respond 节点让它查看历史消息，就能体现记忆能力。