from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END


class AdvancedIntentState(TypedDict):
    user_input: str
    intent: Literal["help", "greeting", "goodbye", "unknown"]
    response: str


def classify_advanced(state: AdvancedIntentState) -> dict:
    """高级分类：识别多种意图"""
    text = state["user_input"].lower()

    # 多关键词匹配
    if any(word in text for word in ["帮助", "help", "支持", "怎么用"]):
        intent = "help"
        print("[分类] 帮助意图")
    elif any(word in text for word in ["你好", "hi", "hello", "嗨", "您好"]):
        intent = "greeting"
        print("[分类] 问候意图")
    elif any(word in text for word in ["再见", "拜拜", "bye", "退出", "结束"]):
        intent = "goodbye"
        print("[分类] 告别意图")
    else:
        intent = "unknown"
        print("[分类] 未知意图")

    return {"intent": intent}


def help_response(state: AdvancedIntentState) -> dict:
    responses = {
        "help": "🔧 支持功能：\n- 输入'帮助'获取支持\n- 输入'你好'进行问候\n- 输入'再见'结束对话",
        "greeting": "👋 你好！有什么我可以帮你的吗？",
        "goodbye": "👋 再见！祝你有美好的一天！",
        "unknown": "🤔 我不太明白你的意思。输入'帮助'查看可用命令。"
    }
    return {"response": responses[state["intent"]]}


# 构建图
builder = StateGraph(AdvancedIntentState)
builder.add_node("classify", classify_advanced)
builder.add_node("respond", help_response)

builder.set_entry_point("classify")
builder.add_edge("classify", "respond")
builder.add_edge("respond", END)

graph = builder.compile()

# 测试
test_cases = ["你好", "我需要帮助", "再见", "今天天气真好"]
for inp in test_cases:
    result = graph.invoke({"user_input": inp, "intent": "unknown", "response": ""})
    print(f"输入: {inp:12} → 意图: {result['intent']:8} → 回复: {result['response']}")