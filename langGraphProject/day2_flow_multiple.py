from typing import TypedDict
from langgraph.graph import StateGraph, END

class DecideState(TypedDict):
    input_text: str
    is_question: bool
    response: str

def classify(state: DecideState) -> DecideState:
    """简单规则判断是否问句"""
    is_q = state["input_text"].strip().endswith("?")
    print(f"[分类]是否为问句： {is_q}")
    return {"is_question": is_q,}

def answer_question(state: DecideState) -> DecideState:
    return {"response": f"这是个问题： {state['input_text']}"}

def answer_statement(state: DecideState) -> DecideState:
    return {"response": f"你陈述了： {state['input_text']}"}

def router_question(state: DecideState):
    if state["is_question"]:
        return "question_node"
    else:
        return "statement_node"


# 3. 构建图
builder = StateGraph(DecideState)

# 添加节点
builder.add_node("classify", classify)
builder.add_node("question_node", answer_question)
builder.add_node("statement_node", answer_statement)

builder.set_entry_point("classify")
builder.add_conditional_edges(
    "classify",
    router_question,
    {
        "question_node": "question_node",
        "statement_node": "statement_node",
    }
)

builder.add_edge("question_node", END)
builder.add_edge("statement_node", END)

graph = builder.compile()

# 测试
for text in ["你好吗?", "今天天气不错"]:
    res = graph.invoke({"input_text": text, "is_question": False, "response": ""})
    print(f"输入：{text} -> {res['response']} \n")

from langchain_core.runnables.graph import MermaidDrawMethod

