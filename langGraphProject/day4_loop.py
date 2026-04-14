from typing import  Annotated, List, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
import random

MAX_RETRIES = 3

class CragState(TypedDict):
    query: str
    documents: List[str]
    quality_score: float
    retry_count: int

def retrieve_node(state: CragState):
    query = state["query"]
    print(f"[检索] 正在搜索：'{query}'...")

    if "正确" in query:
        docs = ['这是关于LangGraph的核心文档']

    else:
        docs = []

    return { "documents": docs }

def evaluate_node(state: CragState):
    docs = state["documents"]
    print(f"【评估】 找到{len(docs)}篇文档，正在评估质量...")

    if len(docs) > 0:
        return { "quality_score": 1.0}
    else:
        return { "quality_score": 0.0}

def rewrite_node(state: CragState):
    old_query = state["query"]
    print(f"【重写】 质量太差， 正在重写查询 '{old_query}' -> '正确关键词'")

    randomNum = format(random.random(), '.2f')


    print("randomNum===", randomNum)
    if float(randomNum) >= 0.8:
        new_query = f"正确 {old_query}"
    else:
        new_query = f"{old_query}{randomNum}"



    current_counte = state.get("retry_count", 0)

    return {
        "query": new_query,
        "retry_count": current_counte + 1
    }

def decide_next(state: CragState) -> Literal["generate", "rewrite"]:
    # 优先检查重试次数
    if state.get('retry_count', 0) >= MAX_RETRIES:
        print(f"【决策】 已重试{MAX_RETRIES}次，放弃检索，直接进入生成环节")
        return "generate" # 强制流向生成节点，即使文档为空

    """根据评分决定下一步"""
    score = state.get("quality_score", 0)

    if state.get("retry_count", 0) >= 3:
        print(f"【系统】， 达到最大充实次数，强制结束")
        return "generate"

    if score >= 0.5:
        return "generate"
    else:
        return "rewrite"

builder = StateGraph(CragState)

builder.add_node("retrieve", retrieve_node)
builder.add_node("evaluate", evaluate_node)
builder.add_node("rewrite", rewrite_node)
builder.add_node("generate", lambda state: print("【生成】 基于文档生成答案..."))

builder.add_edge(START, 'retrieve')
builder.add_edge("retrieve", 'evaluate')

builder.add_conditional_edges(
    "evaluate",
    decide_next,
    {
        "generate": "generate",
        "rewrite": "rewrite",
    }
)

builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)

graph = builder.compile()

# 设置最大执行步数为 10 步
# 如果超过 10 步还没结束，LangGraph 会抛出 GraphRecursionError
#注意：这是一个“硬性刹车”。如果触发，程序会报错。这适合开发阶段的调试，防止卡死控制台。
config = {"recursion_limit": 10}

if __name__ == "__main__":
    print("--- 🚀 启动 CRAG 循环演示 ---")
    # 初始查询：故意给一个模糊的查询
    inputs = {"query": "LangGraph 教程", "retry_count": 0}
    try:
        for output in graph.stream(inputs, stream_mode="values", config=config):
            print(f"当前状态 -> 查询: {output['query']}, 重试: {output['retry_count']}")
            print("-" * 30)
    except Exception as e:
        print(f"触发熔断： {e}")