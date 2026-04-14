from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal

from .state import CustomerState
from .nodes import (
    analyze_node, presale_node, aftersale_node,
complaint_node, human_agent_node
)

def create_customer_service_graph():
    """创建智能客服路由图"""
    # 初始化图
    workflow = StateGraph(CustomerState)

    # 添加节点
    workflow.add_node('analyze', analyze_node)
    workflow.add_node('presale', presale_node)
    workflow.add_node('aftersale', aftersale_node)
    workflow.add_node('complaint', complaint_node)
    workflow.add_node('human_agent', human_agent_node)

    # 设置入口
    workflow.set_entry_point("analyze")

    # 添加条件路由：分析完成后根据意图路由（不在这里处理人工转接）
    def route_after_analysis(state: CustomerState) -> Literal[
        "presale", "aftersale", "complaint"
    ]:
        """根据意图路由到对应节点，人工转接在业务节点内部处理"""


        # state['intent']：直接取值，找不到键会直接报错（程序崩溃）
        # state.get('intent')：安全取值，找不到键不会报错，默认返回 None, state.get('intent', 0 ): 没有就返回0
        # 根据意图路由
        intent = state.get('intent')
        if intent == 'presale':
            print(f"📍 路由到售前节点")
            return "presale"
        elif intent == 'aftersale':
            print(f"📍 路由到售后节点")
            return "aftersale"
        elif intent == 'complaint':
            print(f"📍 路由到投诉节点")
            return "complaint"
        else:
            # 默认走售后（未识别意图）
            print(f"📍 未识别意图，默认路由到售后节点")
            return 'aftersale'

    # 添加条件边
    workflow.add_conditional_edges(
        'analyze',
        route_after_analysis,
        {
            "presale": "presale",
            "aftersale": "aftersale",
            "complaint": "complaint"
        }
    )

    # 业务节点处理完后结束
    workflow.add_edge("presale", END)
    workflow.add_edge("aftersale", END)
    workflow.add_edge("complaint", END)
    workflow.add_edge("human_agent", END)

    # 编译图（添加checkpoint支持状态持久化）
    memory = InMemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


# 可选：添加更复杂的图结构，支持投诉节点内转人工后的二次处理
def create_advanced_customer_service_graph():
    """创建高级客服路由图（支持投诉节点内转人工）"""

    workflow = StateGraph(CustomerState)

    # 添加节点
    workflow.add_node("analyze", analyze_node)
    workflow.add_node("presale", presale_node)
    workflow.add_node("aftersale", aftersale_node)
    workflow.add_node("complaint", complaint_node)
    workflow.add_node("human_agent", human_agent_node)

    workflow.set_entry_point("analyze")

    # 意图路由
    def route_by_intent(state: CustomerState) -> Literal["presale", "aftersale", "complaint"]:
        intent = state.get("intent")
        if intent == "presale":
            return "presale"
        elif intent == "complaint":
            return "complaint"
        else:
            return "aftersale"

    workflow.add_conditional_edges("analyze", route_by_intent, {
        "presale": "presale",
        "aftersale": "aftersale",
        "complaint": "complaint"
    })

    # 投诉节点后检查是否需要转人工
    def after_complaint(state: CustomerState) -> Literal["human_agent", END]:
        if state.get("need_human", False):
            print(f"🚨 投诉安抚失败，转接人工客服")
            return "human_agent"
        return END

    workflow.add_conditional_edges("complaint", after_complaint, {
        "human_agent": "human_agent",
        END: END
    })

    # 其他节点直接结束
    workflow.add_edge("presale", END)
    workflow.add_edge("aftersale", END)
    workflow.add_edge("human_agent", END)

    memory = InMemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app

def print_graph_structure():
    """打印图结构用于调试"""
    print("=" * 50)
    print("智能客服路由系统 - Graph结构（修正版）")
    print("=" * 50)
    print("节点流程:")
    print("  用户输入 → analyze (情绪+意图分析)")
    print("              ↓")
    print("         [根据意图路由]")
    print("              ↓")
    print("    ┌─────────┼─────────┐")
    print("    ↓         ↓         ↓")
    print("  售前节点  售后节点  投诉节点")
    print("    ↓         ↓         ↓")
    print("  直接结束  直接结束  [检查是否需要转人工]")
    print("                      ↓")
    print("                需要 → human_agent")
    print("                不需要 → END")
    print("=" * 50)
    print("\n情绪处理策略:")
    print("  • 愤怒/沮丧用户 → 标记 need_senior_agent=True")
    print("  • 仍然先路由到对应意图节点（投诉/售后）")
    print("  • AI尝试安抚，失败后再转高级客服")
    print("=" * 50)