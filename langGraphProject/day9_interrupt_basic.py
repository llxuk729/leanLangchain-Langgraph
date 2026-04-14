from typing import  TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END,START
from langgraph.checkpoint.memory import InMemorySaver
import operator

from pyexpat.errors import messages


class AgentState(TypedDict):
    order_id: str
    refund_amount: float
    approval_status: str # Literal["pending","approved" "rejected"]
    messages: Annotated[list, operator.add]

def calculate_refund(state: AgentState):
    print(f"🤖 [AI] 正在分析订单 {state['order_id']}...")
    # 模拟 AI 计算出需要退款 1500 元
    return { "refund_amount": 1500,
             "messages": ["AI: 建议退款 1500 元"]}

def process_payment(state: AgentState):
    # 只有当状态为 approved 时才会真正执行
    if state.get("approval_status") == "approved":
        print(f"💰 [系统] 打款成功！已向订单 {state['order_id']} 退还 {state['refund_amount']} 元。")
        return {"messages": ["系统: 打款成功"]}
    else:
        print("🚫 [系统] 审批未通过，取消打款。")
        return {"messages": ["系统: 取消打款"]}

builder = StateGraph(AgentState)
builder.add_node("calculate", calculate_refund)
builder.add_node("payment", process_payment)

# 设置流程：开始 -> 计算 -> (中断点) -> 打款 -> 结束
builder.add_edge(START, "calculate")
builder.add_edge('calculate', "payment")
builder.add_edge("payment", END)

# 4. 关键配置：Checkpointer + Interrupt
# 使用 InMemorySaver 进行内存持久化
memory = InMemorySaver()
# ⚠️ 核心：在进入 payment 节点之前暂停
graph = builder.compile(checkpointer=memory, interrupt_before=['payment'])

config = {"configurable": {"thread_id": "refund_order_123"}}

# --- 第一步：启动流程 ---
print("=== 启动退款流程 ===")
# 传入初始订单信息
inputs = {"order_id": "ORD-888", "approval_status": "pending"}
graph.invoke(inputs, config=config)

# --- 第二步：人工介入 (模拟控制台输入) ---
print("\n=== ⏸️ 流程已暂停，等待人工审批 ===")
print("当前状态：等待管理员确认...")

# 模拟你在控制台看到输出后，决定“批准”
# 我们通过更新状态来模拟人工的决策

human_decision = input("是否批准退款？(y/n): ")
if human_decision.lower() == "y":
    update_state = {"approval_status": "approved"}
    print("👤 [管理员] 批准通过！")
else:
    update_state = {"approval_status": "rejected"}
    print("👤 [管理员] 拒绝退款。")

# --- 第三步：恢复流程 ---
# 再次 invoke，传入更新后的状态，图会从暂停点（payment 节点前）继续执行
graph.invoke(update_state, config=config)