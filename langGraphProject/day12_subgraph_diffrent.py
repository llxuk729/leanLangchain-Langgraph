# 模式二：不同状态模式（生产环境推荐）
from typing import TypedDict
from langgraph.graph import StateGraph, START

# 1. 定义父图和子图的私有State
class ParentState(TypedDict):
    query: str  # 父图只有用户查询

class SubgraphState(TypedDict):
    processed_input: str  # 子图有自己的处理字段
    internal_log: str


# 2. 构建子图
def sub_process(state: SubgraphState):
    # 子图在自己的私有状态上工作
    return {"internal_log": f"Processed: {state['processed_input']}"}

sub_builder = StateGraph(SubgraphState)
sub_builder.add_node("sub_process", sub_process)
sub_builder.add_edge(START, "sub_process")
sub_graph = sub_builder.compile()

# 3. 构建父图，并定义“翻译官”节点
def call_subgraph(state: ParentState):
    # 输入映射：将父图状态 转换成 子图需要的输入
    sub_input = {"processed_input": state["query"]}
    # 调用子图
    sub_output = sub_graph.invoke(sub_input)
    # 输出映射：将子图输出 转换回 父图状态
    return {"query": f"{state['query']} {sub_output['internal_log']}"}

parent_builder = StateGraph(ParentState)
parent_builder.add_node("call_subgraph", call_subgraph)
parent_builder.add_edge(START, "call_subgraph")
parent_graph = parent_builder.compile()

# 执行
result = parent_graph.invoke({"query": "Hello"})
print(result)
# 输出: {'query': 'Hello Processed: Hello'}