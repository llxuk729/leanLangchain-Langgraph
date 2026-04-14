from typing import Annotated, List
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from operator import add
from langchain_core.messages import HumanMessage, AIMessage


# ==========================================
# 1. 定义状态
# ==========================================
class AgentState(TypedDict):
    # 【列表累加】
    # 使用 add_messages，不仅追加，还能处理 ID 去重
    messages: Annotated[List, add_messages]

    # 【数值累加】
    # 记录整个流程经过了多少个节点步骤
    step_count: Annotated[int, add]

    # 【列表累加】
    # 记录每个节点的处理标签
    processing_log: Annotated[List[str], add]


# ==========================================
# 2. 定义节点
# ==========================================

def node_1(state: AgentState):
    """节点 1: 接收输入并计数"""
    print("🤖 [节点 1] 收到消息，正在处理...")

    # 返回更新：
    # 1. 追加一条 AI 消息
    # 2. step_count + 1
    # 3. log 列表追加一条记录
    return {
        "messages": [AIMessage(content="我是节点 1，我已经处理了你的请求。")],
        "step_count": 1,
        "processing_log": ["[节点 1] 处理完成"]
    }


def node_2(state: AgentState):
    """节点 2: 继续处理"""
    print("🤖 [节点 2] 基于上下文继续处理...")

    return {
        "messages": [AIMessage(content="我是节点 2，我知道之前发生了什么。")],
        "step_count": 1,  # 注意：这里也是 +1，Reducer 会自动累加到总数上
        "processing_log": ["[节点 2] 处理完成"]
    }


# ==========================================
# 3. 构建图
# ==========================================
builder = StateGraph(AgentState)

# 添加节点
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)

# 定义流转逻辑：开始 -> 节点 1 -> 节点 2 -> 结束
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

app = builder.compile()

# ==========================================
# 4. 运行演示
# ==========================================
if __name__ == "__main__":
    print("--- 🚀 开始演示 Reducer 累加效果 ---\n")

    # 初始输入：用户说了三句话（模拟多轮对话或批量输入）
    # 注意：这里我们一次性输入多条 HumanMessage，看看它们是如何被保留的
    initial_input = {
        "messages": [
            HumanMessage(content="你好，我想问个问题。"),
            HumanMessage(content="这是第二个问题。"),
            HumanMessage(content="这是第三个问题。")
        ],
        "step_count": 0,
        "processing_log": []
    }

    # 使用 "values" 模式，可以看到每一步合并后的完整状态
    for output in app.stream(initial_input, stream_mode="values"):
        print(f"\n=== 当前状态快照 ===")
        print(f"📝 步骤计数 (step_count): {output['step_count']}")
        print(f"📜 消息总数 (messages): {len(output['messages'])}")
        print(f"🔍 处理日志 (log): {output['processing_log']}")
        print("-" * 30)

    print("\n✅ 最终结果验证：")
    # 获取最终状态
    final_state = app.invoke(initial_input)
    print(f"最终步骤计数: {final_state['step_count']} (应为 2)")
    print(f"最终消息数量: {len(final_state['messages'])} (应为 3条用户输入 + 2条AI回复 = 5)")
    print(f"最终日志: {final_state['processing_log']}")