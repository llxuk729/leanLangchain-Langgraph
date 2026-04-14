from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from typing import TypedDict, List, Optional
import uuid


class TravelState(TypedDict):
    destination: str
    attractions: List[str]
    selected_attraction: Optional[str]
    itinerary: Optional[str]
    user_confirmed: bool


def search_attractions(state: TravelState):
    """搜索景点"""
    print(f"\n🔍 正在搜索 {state['destination']} 的景点...")
    attractions_db = {
        "北京": ["故宫", "长城", "天坛", "颐和园"],
        "上海": ["外滩", "迪士尼", "豫园", "东方明珠"]
    }
    attractions = attractions_db.get(state["destination"], ["景点A", "景点B"])
    print(f"   找到: {', '.join(attractions)}")
    return {"attractions": attractions}


def select_attraction(state: TravelState):
    """选择景点（实际逻辑，不需要 interrupt）"""
    print(f"\n🤖 正在选择景点...")
    # 这里只是业务逻辑，不包含 interrupt
    attractions = state["attractions"]
    # 默认选第一个
    selected = attractions[0] if attractions else "默认"
    print(f"   默认选择: {selected}")
    return {"selected_attraction": selected}


def confirm_selection(state: TravelState):
    """确认选择"""
    print(f"\n🤖 确认选择...")
    return {"user_confirmed": True}


def plan_itinerary(state: TravelState):
    """规划行程"""
    print(f"\n📝 为 {state['selected_attraction']} 规划行程...")
    itinerary = f"Day 1: 游览 {state['selected_attraction']}"
    return {"itinerary": itinerary}


# 构建图

builder = StateGraph(TravelState)
builder.add_node("search", search_attractions)
builder.add_node("select", select_attraction)
builder.add_node("confirm", confirm_selection)
builder.add_node("plan", plan_itinerary)
builder.add_edge(START, "search")
builder.add_edge("search", "select")
builder.add_edge("select", "confirm")
builder.add_edge("confirm", "plan")
builder.add_edge("plan", END)

# 只在本地运行时使用记忆
if __name__ == "__main__":
    from langgraph.checkpoint.memory import InMemorySaver
    checkpointer = InMemorySaver()
    memory = InMemorySaver()
    # 关键：在 select 节点之前中断，让用户有机会修改

    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["select"]  # 在执行 select 之前中断
    )
else:
    # 给 Studio/API 使用，不加 checkpointer
    graph = builder.compile()




# ============ 正确的 HITL 使用方式 ============

def run_with_human_input():
    """手动处理中断"""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("\n" + "=" * 50)
    print("开始交互式旅行规划")
    print("=" * 50)

    # 第一次调用 - 会中断在 select 之前
    print("\n📌 步骤1: 执行到 select 节点前...")
    for event in graph.stream({"destination": "北京"}, config):
        print(f"   执行节点: {event}")

    # 获取当前状态
    snapshot = graph.get_state(config)
    print(f"\n📌 当前状态: {snapshot.values}")
    print(f"   下一个节点: {snapshot.next}")

    # 让用户选择
    attractions = snapshot.values["attractions"]
    print(f"\n📢 请选择景点:")
    for i, attr in enumerate(attractions, 1):
        print(f"   {i}. {attr}")

    user_choice = input("\n请输入数字: ")
    idx = int(user_choice) - 1
    selected = attractions[idx]

    # 更新状态并继续
    print(f"\n📌 步骤2: 更新选择为 {selected}，继续执行...")
    graph.update_state(config, {"selected_attraction": selected}, as_node="select")

    # 继续执行
    for event in graph.stream(None, config):
        print(f"   执行节点: {event}")

    # 最终结果
    final_state = graph.get_state(config).values
    print(f"\n✅ 最终行程: {final_state['itinerary']}")


# 运行示例
if __name__ == "__main__":
    run_with_human_input()