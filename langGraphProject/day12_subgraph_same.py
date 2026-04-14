# 模式一：共享状态模式
# 父图和子图共用部分相同的State键（如messages），子图可直接读写这些共享键
from typing import  TypedDict
from langgraph.graph import  StateGraph, START

# 1. 定义父图和子图共享的State
class State(TypedDict):
    foo: str

# 2. 构建子图
def sub_node_1(state: State):
    # 子图直接读写共享的 'foo'
    return {"foo": state["foo"] + " world"}
subgraph_builder = StateGraph(State)
subgraph_builder.add_node(sub_node_1)
subgraph_builder.add_edge(START, "sub_node_1")
# 编译子图
subgraph = subgraph_builder.compile()
# 3. 构建父图，并将编译好的子图作为一个节点添加
def parent_node(state: State):
    return {"foo": state["foo"] + " hello"}

parent_builder = StateGraph(State)
parent_builder.add_node("parent_node", parent_node)
# 关键：直接将子图对象作为节点函数传入
parent_builder.add_node("subgraph_node", subgraph)
parent_builder.add_edge(START, "parent_node")
parent_builder.add_edge("parent_node", "subgraph_node")
parent_graph = parent_builder.compile()

# 执行
initial_state = {"foo": "Hi"}
for event in parent_graph.stream(initial_state):
    print(event)
# 输出会显示 foo 的值依次变为: "Hi hello" -> "Hi hello world"