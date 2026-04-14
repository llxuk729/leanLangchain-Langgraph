from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal

from .state import CustomerState
from .nodes import (
    analyze_node, presale_node, aftersale_node,
complaint_node, human_agent_node
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

def create_customer_service_graph():
    """创建优化后的智能客服路由图"""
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

        # 根据意图路由
        intent = state.get('intent')
        if intent == 'presale':
            print(f"📍 [路由] 售前咨询 → 售前节点（目标：3轮内促成转化）")
            return "presale"
        elif intent == 'complaint':
            print(f"📍 [路由] 投诉处理 → 投诉节点（目标：安抚情绪）")
            return "complaint"
        else:
            # 默认走售后（未识别意图）
            print(f"📍 [路由] 售后问题 → 售后节点（目标：5轮后引导工单）")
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

    # 售前节点后的路由
    def after_presale(state: CustomerState) -> Literal["human_agent", END]:
        if state.get("need_human", False):
            print(f"🔄 [售前] {state['conversation_turn']}轮对话结束，转人工销售")
            return "human_agent"
        print(f"🔄 [售前] 继续第{state['conversation_turn']}轮对话")
        return END

    workflow.add_conditional_edges("presale", after_presale, {
        "human_agent": "human_agent",
        END: END
    })

    # 售后节点后的路由
    def after_aftersale(state: CustomerState) -> Literal["human_agent", END]:
        if state.get("need_ticket", False):
            print(f"🔄 [售后] {state['conversation_turn']}轮对话结束，引导提交工单")
        return END  # 售后不需要转人工，直接结束

    workflow.add_conditional_edges("aftersale", after_aftersale, {
        END: END
    })

    # 投诉节点后的路由
    def after_complaint(state: CustomerState) -> Literal["human_agent", END]:
        if state.get("need_human", False):
            print(f"🔄 [投诉] 安抚失败，转高级客服")
            return "human_agent"
        return END

    workflow.add_conditional_edges("complaint", after_complaint, {
        "human_agent": "human_agent",
        END: END
    })


    workflow.add_edge("human_agent", END)

    # 创建序列化器，配置 allowed_msgpack_modules 白名单
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("customer_service_bot_advance.state", "Emotion"),
            ("customer_service_bot_advance.state", "Intent"),
        ]
    )

    # 编译图（添加checkpoint支持状态持久化）
    memory = InMemorySaver(serde=serde)
    app = workflow.compile(checkpointer=memory)

    return app


def print_graph_structure():
    print("=" * 60)
    print("优化版智能客服路由系统")
    print("=" * 60)
    print("\n【路由策略】")
    print("  售前 → 3轮AI对话 → 转人工销售（促成转化）")
    print("  售后 → 5轮AI对话 → 引导提工单（标准化）")
    print("  投诉 → 2轮AI安抚 → 转高级客服（升级处理）")
    print("\n【情绪处理】")
    print("  愤怒/沮丧用户 → 标记高级关注 → 快速转人工")
    print("=" * 60)