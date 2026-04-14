from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List, Optional
import uuid

# ---------------------- 状态定义
class TravelState(TypedDict):
    destination: str
    attractions: List[str]
    selected_attraction: Optional[str]
    itinerary: Optional[str]

# ---------------------- 节点函数
def search_attractions(state: TravelState):
    attractions_db = {
        "北京": ["故宫", "长城", "天坛", "颐和园"],
        "上海": ["外滩", "迪士尼", "豫园", "东方明珠"]
    }
    attractions = attractions_db.get(state["destination"], ["景点A", "景点B"])
    return {"attractions": attractions}

def select_attraction(state: TravelState):
    selected = state["attractions"][0] if state["attractions"] else "默认景点"
    return {"selected_attraction": selected}

def plan_itinerary(state: TravelState):
    itinerary = f"Day 1: 游览{state['selected_attraction']}..."
    return {"itinerary": itinerary}

# ---------------------- 构建流程（永远不加 checkpointer）
builder = StateGraph(TravelState)
builder.add_node("search", search_attractions)
builder.add_node("plan", plan_itinerary)
builder.add_node("select", select_attraction)
builder.add_edge(START, "search")
builder.add_edge("search", "select")
builder.add_edge("select", "plan")
builder.add_edge("plan", END)

# ---------------------- ✅ 核心：永远只编译无 checkpointer 的图
graph = builder.compile()

# ---------------------- ✅ 本地运行逻辑（动态注入 checkpointer）
if __name__ == "__main__":
    # 只有本地运行时，才创建带记忆的新图！
    from langgraph.checkpoint.memory import InMemorySaver
    checkpointer = InMemorySaver()
    graph_with_memory = builder.compile(checkpointer=checkpointer)

    # 下面全部用 graph_with_memory
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("=== 用户: 帮我规划北京一日游 ===")
    result = graph_with_memory.invoke({"destination": "北京"}, config=config)
    print(f"AI: 推荐景点 {result['selected_attraction']}")
    print(f"行程: {result['itinerary']}")

    print("\n=== 用户: 不对，换一个景点 ===")
    history = list(graph_with_memory.get_state_history(config))
    before_select = next(s for s in history if s.next == ("select",))

    current_state = graph_with_memory.get_state(config).values
    available_attractions = current_state["attractions"]
    new_selection = available_attractions[1]

    fork_config = graph_with_memory.update_state(
        before_select.config,
        {"selected_attraction": new_selection},
        as_node="select"
    )

    fork_result = graph_with_memory.invoke(None, fork_config)
    print(f"AI: 更新后景点 {fork_result['selected_attraction']}")
    print(f"更新行程: {fork_result['itinerary']}")