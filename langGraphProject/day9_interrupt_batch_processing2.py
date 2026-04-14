# 并行任务的逐个审批 (Batch Processing)
# 核心难点：LangGraph 的 interrupt_before 是在节点执行前暂停。如果你有 5 个并行的 refund_node，它们会同时暂停。默认情况下，你很难单独控制“只恢复第 1 个，让第 2 个继续暂停”。
# 最佳实践方案：
# 不要依赖图的并行结构来做“逐个审批”，而是将“逐个审批”的逻辑内化到状态处理中。
# 策略：
# 收集阶段：让所有并行任务先完成计算，汇聚到一个列表 pending_refunds 中。
# 审批节点：设计一个专门的 approval_node。
# 它检查列表中是否有未处理的项。
# 如果有，取出第一项，调用 interrupt() 展示给用户。
# 根据用户反馈，更新该项的状态（Approved/Rejected）。
# 关键点：节点执行完后，通过条件边判断是否还有未处理项。如果有，再次回到 approval_node，处理下一个。
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from typing import List, TypedDict
from langgraph.checkpoint.memory import InMemorySaver


print("\n🚀 ===== LangGraph 逐个审批 （input 模拟人工） =====\n")


class State(TypedDict):
    refund_requests: List[dict]
    processed_count: int
    approval_results: List[dict]
    last_decision: str


def approval_node(state):
    print("\n📍 进入 approval_node")
    print(f"📦 当前 state: {state}")

    requests = state["refund_requests"]
    results = state.get("approval_results", [])
    idx = state.get("processed_count", 0)

    # 1. 判断是否处理完
    if idx >= len(requests):
        print("✅ 所有审批已完成，准备跳转 finish\n")
        return Command(goto="finish")

    current_request = requests[idx]
    print(f"🔔 正在审批第 {idx + 1} 笔退款: {current_request}")

    # 🔥 触发中断（LangGraph 会在这里停住）
    interrupt(
        value={
            "msg": f"审批第 {idx + 1} 笔退款",
            "amount": current_request["amount"],
        }
    )
    # ⚠️ 实际决策由外部 input 决定（见主流程）
    last_decision = state.get('last_decision')

    results.append({
        "id": current_request["id"],
        "amount": current_request["amount"],
        "decision": last_decision

    })
    print(f"👤 审批结果已写入 state: {last_decision}")

    # ⚠️ 注意：这里不会立刻执行，要等 resume
    print(f"👤 收到人工审批结果（见下方）")

    # 4. 推进计数器
    return {
        "approval_results": results,
        "processed_count": idx + 1}


def finish_node(state):
    print("\n🎉 所有退款审批流程彻底结束")
    print(f"📦 最终 state: {state}")

    all_approved = True
    for r in state["approval_results"]:
        status = "✅ 通过" if r["decision"] == "approve" else "❌ 拒绝"
        print(f"  - 订单 {r['id']} | {r['amount']} 元 | {status}")
        if r["decision"] != "approve":
            all_approved = False

    if all_approved:
        print("\n💰 所有退款均已通过，可执行打款")
    else:
        print("\n🚫 存在被拒绝的退款，终止打款")
    return {}


# --- 构建图 ---
builder = StateGraph(State)
builder.add_node("approver", approval_node)
builder.add_node("finish", finish_node)

builder.add_edge(START, "approver")


def should_continue(state):
    print("\n🔁 判断是否需要继续审批...")
    if state["processed_count"] < len(state["refund_requests"]):
        print("➡️ 还有未审批项，回到 approver\n")
        return "approver"
    print("➡️ 无更多审批项，前往 finish\n")
    return "finish"


builder.add_conditional_edges("approver", should_continue)
builder.add_edge("finish", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# --- 运行 ---
config = {"configurable": {"thread_id": "refund-001"}}

initial_state = {
    "refund_requests": [
        {"id": 1, "amount": 100},
        {"id": 2, "amount": 200},
        {"id": 3, "amount": 300},
    ],
    "processed_count": 0,
    "approval_results": []
}

print("🧪 第一次 invoke（会停在 interrupt）")
graph.invoke(initial_state, config)

print("\n⏸️ 当前流程已中断，等待人工审批")

# ✅ 用 input() 模拟真实人工审批
while True:
    snapshot = graph.get_state(config)
    tasks = snapshot.tasks

    if not tasks:
        print("\n✅ 所有审批已完成，程序退出")
        break

    decision = input('\n👉 请输入审批结果（approve / reject）：').strip().lower()

    if decision not in ("approve", "reject"):
        print("⚠️ 请输入 approve 或 reject")
        continue
    print(f"📤 提交审批结果: {decision}")
    graph.invoke(
        Command(resume=decision, update={"last_decision": decision}),
        config
    )