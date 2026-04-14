# Fork（分叉）- 修改状态后重新执行
from langgraph.graph import  StateGraph, START, END

from typing import TypedDict, Annotated
import uuid


class State(TypedDict):
    topic: str
    joke: str

def generate_topic(state: State):
    print('生成主题...')
    return {"topic": "socks in the dryer"}

def write_joke(state: State):
    print(f"基于主题 '{state['topic']}' 写笑话...")
    return {"joke": f"Why do {state['topic']} disappear? They elope!"}


builder = (
    StateGraph(State)
            .add_node("generate_topic", generate_topic)
            .add_node("write_joke", write_joke)
         .add_edge(START, 'generate_topic')
         .add_edge('generate_topic', 'write_joke')

         )

# ---------------------- ✅ 本地运行逻辑（动态注入 checkpointer）
if __name__ == "__main__":
    from langgraph.checkpoint.memory import InMemorySaver, InMemorySaver
    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({}, config)
    print(f"初始结果：{result['joke']}")



    history = list(graph.get_state_history(config))
    before_joke = next(s for s in history if s.next == ('write_joke',))


    replay_result = graph.invoke(None, before_joke.config)
    print(f"Replay 结果： {replay_result['joke']}")

    # Fork: 修改topic
    fork_config = graph.update_state(
        before_joke.config,
        {"topic": "chickens crossing the road"}  # 修改状态
    )

    # 从fork点继续执行
    fork_result = graph.invoke(None, fork_config)
    print(f"Fork结果: {fork_result['joke']}")

    # 验证原始历史仍在
    original_history = list(graph.get_state_history(config))
    print(f"Checkpoint数量: {len(original_history)}")  # 包含原始+新分支
else:
    graph = builder.compile()