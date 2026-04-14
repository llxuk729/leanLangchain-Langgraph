# Time Travel 以下几个核心维度的用法：
#1. 任意历史回溯（不仅仅是中断点）
# LangGraph 允许你回溯到历史上任何一个自动保存的检查点，哪怕当时并没有中断
# 可以直接通过 thread_id 和 checkpoint_id 找到任何一个自动保存的检查点的状态快照，读取它，甚至基于它重新开始
#不需要代码里预先埋 interrupt()，它是基于持久化层（Checkpointer）的通用能力

import time
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig

# --- 1. 定义状态 ---
class State(TypedDict):
    step_count: int
    data: str

# --- 2. 定义节点 (模拟业务逻辑) ---
def node_1(state: State):
    print(f"🔵 执行 Node 1... (当前数据: {state.get('data', '空')})")
    # 模拟一个“错误”的数据生成
    return {"data": "原始数据_有点问题", "step_count": state["step_count"] + 1}

def node_2(state: State):
    print(f"🟢 执行 Node 2... (处理数据: {state['data']})")
    # 基于 Node 1 的数据继续处理
    return {"data": state["data"] + " -> 经过Node2处理", "step_count": state["step_count"] + 1}

def node_3(state: State):
    print(f"🔴 执行 Node 3... (最终处理: {state['data']})")
    return {"data": state["data"] + " -> 完成", "step_count": state["step_count"] + 1}

# --- 3. 构建图 ---
builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", "node_3")
builder.add_edge("node_3", END)

# --- 4. 编译图 (必须启用 checkpointer) ---
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# --- 5. 执行流程 (第一次运行) ---
config = {"configurable": {"thread_id": "thread-time-travel"}}
initial_state = {"step_count": 0, "data": "初始值"}

print("🚀 === 第一次运行：完整流程 ===")
# 运行整个流程
final_state = graph.invoke(initial_state, config)
print(f"最终结果: {final_state['data']}\n")

# --- 6. 时间旅行：查看历史快照 ---
print("🔍 === 查看历史快照 ===")
# get_state_history 返回一个生成器，按时间倒序排列（最新的在最前）
# 我们把它转换成列表方便查看
history = list(graph.get_state_history(config))

print(f"历史步骤总数: {len(history)}")
# 注意：history[0] 是最后一步 (node_3 之后), history[1] 是 node_2 之后...
# 我们想要回到 node_1 之后，所以应该是倒数第 3 个快照 (或者索引为 2)
target_snapshot = history[2]

print(f"目标快照 (Node 1 后) 的数据: {target_snapshot.values['data']}")
print(f"目标快照的 Config (Checkpoint ID): {target_snapshot.config}\n")

# --- 7. 时间旅行：修改状态并重跑 ---
print("🔧 === 修正历史并重来 ===")

# 我们想基于 Node 1 结束时的状态修改数据
# 假设我们发现数据应该是 "修正后的数据"
new_data = "修正后的数据_完美"

# 使用 update_state 修改特定检查点的状态
# 关键点：我们传入 target_snapshot.config，告诉 LangGraph 修改哪个时间点的状态
graph.update_state(
    target_snapshot.config,
    {"data": new_data},
    as_node="node_1" # 可选：指明这个更新是发生在 node_1 之后
)

print(f"💡 状态已回滚并修改为: {new_data}")

# --- 8. 从修改点继续运行 ---
print("🚀 === 第二次运行：从修改点继续 ===")
# 再次 invoke，LangGraph 会自动检测到状态发生了变化（checkpoint 变了）
# 它会从最新的检查点（也就是我们刚才修改的那个点）继续往下跑
# 注意：这里不需要传 initial_state，因为它会从检查点读取
result = graph.invoke(None, config)

print(f"修正后的最终结果: {result['data']}")