from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
import operator


# 1. 定义状态结构
class IntentState(TypedDict):
    user_input: str  # 用户输入
    intent: str  # 识别的意图
    response: str  # 回复内容
    history: Annotated[List[str], operator.add]  # 对话历史


# 2. 定义节点函数
def classify_intent(state: IntentState) -> dict:
    """分类节点：识别用户意图"""
    user_input = state["user_input"].lower()

    # 简单的关键词匹配
    if "帮助" in user_input or "help" in user_input:
        intent = "help"
        print(f"[分类] 识别为: 帮助类意图")
    else:
        intent = "general"
        print(f"[分类] 识别为: 普通对话")

    return {
        "intent": intent,
        "history": [f"用户: {state['user_input']}"]
    }


def help_node(state: IntentState) -> dict:
    """帮助节点：提供帮助信息"""
    response = """📚 帮助中心：
1. 输入"帮助"或"help" - 显示此帮助信息
2. 输入其他内容 - 进行普通对话
3. 输入"退出" - 结束对话"""

    print(f"[帮助节点] 提供帮助信息")
    return {
        "response": response,
        "history": [f"助手: {response}"]
    }


def default_node(state: IntentState) -> dict:
    """默认节点：普通回复"""
    response = f"你说的是: {state['user_input']}。需要帮助的话请说'帮助'。"

    print(f"[默认节点] 生成普通回复")
    return {
        "response": response,
        "history": [f"助手: {response}"]
    }


# 3. 条件路由函数
def route_intent(state: IntentState):
    """根据意图决定下一个节点"""
    if state["intent"] == "help":
        return "help_node"
    else:
        return "default_node"


# 4. 构建图
builder = StateGraph(IntentState)

# 添加节点
builder.add_node("classify", classify_intent)
builder.add_node("help_node", help_node)
builder.add_node("default_node", default_node)

# 设置入口点
builder.set_entry_point("classify")

# 添加条件边（从 classify 节点路由）
builder.add_conditional_edges(
    "classify",  # 源节点
    route_intent,  # 路由函数
    {
        "help_node": "help_node",
        "default_node": "default_node"
    }
)

# 添加结束边
builder.add_edge("help_node", END)
builder.add_edge("default_node", END)

# 5. 编译图
graph = builder.compile()


# 6. 测试函数
def test_intent_recognition():
    """测试意图识别"""
    test_inputs = [
        "我需要帮助",
        "今天天气怎么样",
        "help me",
        "你好啊",
        "请帮助我解决问题",
        "随便聊聊"
    ]

    print("=" * 60)
    print("意图识别系统测试")
    print("=" * 60)

    for user_input in test_inputs:
        print(f"\n{'─' * 40}")
        print(f"用户输入: {user_input}")
        print(f"{'─' * 40}")

        # 调用图
        result = graph.invoke({
            "user_input": user_input,
            "intent": "",
            "response": "",
            "history": []
        })

        print(f"\n🤖 回复: {result['response']}")
        print(f"📊 意图: {result['intent']}")
        print(f"📝 历史条数: {len(result['history'])}")


# 运行测试
test_intent_recognition()