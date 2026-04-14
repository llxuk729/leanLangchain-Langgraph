from typing import Annotated, TypedDict

from anyio.lowlevel import checkpoint
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

class State(TypedDict):
    messages: Annotated[list[str], lambda x, y: x + y]
    current_issue: str

# 2. 定义节点：模拟客服回复
def customer_service_node(state: State):
    print(f"🤖 客服收到: {state['messages'][-1]}")
    # 简单逻辑：如果用户说"再见"，则结束，否则继续询问

    if '再见' in state['messages'][-1]:
        return {"messages": ["客服: 祝您生活愉快，再见！"], "current_issue": "closed"}
    else:
        return {"messages": ["客服: 收到，请问还有其他可以帮您吗？"], "current_issue": "ongoing"}

builder = StateGraph(State)
builder.add_node('service', customer_service_node)
builder.add_edge(START, 'service')
builder.add_edge('service', END)

# --- 阶段一：模拟程序正常运行 ---
print("=== 🟢 阶段一：服务正常运行 ===")

# 使用 SqliteSaver 连接到本地文件，这就像连接到了数据库
# check_same_thread=False 是为了在单线程演示中避免 SQLite 的锁定问题
conn = sqlite3.connect('test.db', check_same_thread=False)
checkpointer  = SqliteSaver(conn)
# 编译图，注入 checkpointer
graph = builder.compile(checkpointer=checkpointer)

# 配置线程 ID，这代表当前用户的会话 ID
config = {"configurable": {"thread_id": "user_123"}}

# 用户发起第一轮对话
print("用户: 我的订单还没到。")
graph.invoke({"messages": ["我的订单还没到。"], "current_issue": "shipping"}, config)

# 用户发起第二轮对话
print("用户: 好的，谢谢。")
graph.invoke({"messages": ["好的，谢谢。"], "current_issue": "ongoing"}, config)

print("\n💾 状态已保存到 test.db，现在模拟服务崩溃/重启...\n")


# --- 阶段二：模拟服务重启后恢复 ---
print("=== 🟠 阶段二：服务重启，尝试恢复状态 ===")

# 假设程序重启了，我们需要重新建立连接和图
# 注意：这里我们重新初始化 checkpointer 指向同一个文件
conn_restart = sqlite3.connect('test.db', check_same_thread=False)
checkpointer_restart = SqliteSaver(conn_restart)
graph_restart = builder.compile(checkpointer=checkpointer_restart)

# 关键点：使用相同的 thread_id
config_restart = {"configurable": {"thread_id": "user_123"}}

# 1. 获取历史状态（证明记忆还在）
current_state = graph_restart.get_state(config_restart)
print(f"📜 恢复的历史消息: {current_state.values['messages']}")
print(f"🔍 当前问题状态: {current_state.values['current_issue']}")

# 2. 继续对话（断点续传）
print("用户: 再见")
graph_restart.invoke({"messages": ["再见"], "current_issue": "ongoing"}, config_restart)

# 清理连接
conn.close()
conn_restart.close()