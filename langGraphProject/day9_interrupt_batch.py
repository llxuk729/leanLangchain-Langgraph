# 批量处理中断
from typing import  TypedDict, Annotated, Literal, List
from langgraph.graph import StateGraph, END,START
from langgraph.checkpoint.memory import InMemorySaver
import operator
import time

class State(TypedDict):
    order_id: str
    items: List[str]           # 商品列表
    refund_details: Annotated[List[str], operator.add]  # 并行计算出的退款详情
    approval_decision: str     # 最终的人工决策

def calculate_refund_item_1(state):
    print("🤖 [分支1] 正在计算商品 A 的退款...")
    time.sleep(1)
    return {"refund_details": ["商品A: 退款 100元"]}

def calculate_refund_item_2(state):
    print("🤖 [分支2] 正在计算商品 B 的退款...")
    time.sleep(1)
    return {"refund_details": ["商品B: 退款 200元"]}

def calculate_refund_item_3(state):
    print("🤖 [分支3] 正在计算商品 C 的退款...")
    time.sleep(1)
    return {"refund_details": ["商品B: 退款 150元"]}

def process_batch_payment(state):
    # 这个节点只有在所有中断都被解决后才会执行
    print(f"💰 [系统] 所有退款已批准，正在批量打款: {state['refund_details']}")
    return {
        "approval_decision": 'paid',
    }

builder = StateGraph(State)
builder.add_node('cal_1', calculate_refund_item_1)
builder.add_node('cal_2', calculate_refund_item_2)
builder.add_node('cal_3', calculate_refund_item_3)
builder.add_node('pay', process_batch_payment)

# 定义边：START -> 3个并行计算节点 -> 汇聚到支付节点 -> END
builder.add_conditional_edges(START, lambda state:["cal_1", "cal_2", "cal_3"])
builder.add_edge(["cal_1", "cal_2", "cal_3"], "pay")
builder.add_edge('pay', END)

# 4. 关键配置：并行中断
# 我们在三个计算节点执行完、支付节点执行前设置中断
# 这意味着：三个分支都会跑完计算，但在进入 pay 之前全部卡住
memory = InMemorySaver()
# 策略：在支付前暂停，确保所有并行计算都完成了
graph = builder.compile(checkpointer=memory, interrupt_before=['pay'])

# --- 5. 模拟运行 ---
config = {"configurable": {"thread_id": "batch_refund_001"}}

print("=== 启动并行退款流程 ===")
# 初始输入
graph.invoke({"order_id": "BATCH-999", "items": ["A", "B", "C"]}, config)

# --- 6. 处理多重中断 ---
print("\n=== ⏸️ 流程暂停，检查中断状态 ===")

# 获取当前状态快照
snapshot = graph.get_state(config)
# 查看中断信息
if snapshot.tasks:
    # 在并行中断场景下，tasks 列表里会有多个条目，每个条目代表一个被阻塞的分支
    print(f"待处理的中断任务数：{len(snapshot.tasks)}")
    # 在实际开发中，你可以在这里遍历 snapshot.tasks 来显示所有待办
    for i, task in enumerate(snapshot.tasks):
        print(f"- 待办 {i + 1}: {task.name}")

# --- 7. 人类介入 ---
print("\n=== 👤 管理员审批 ===")
# 假设管理员看了一眼，觉得没问题，直接全部批准
# 注意：我们只需要发送一次 resume 或更新状态，LangGraph 会唤醒所有等待的分支
human_input = input("是否批准所有退款？(y/n): ")

if human_input == 'y':
    # 恢复执行，图会继续运行直到遇到下一个中断或结束
    # 因为三个分支都汇聚到了 'pay' 节点，一旦中断解除，'pay' 就会执行
    graph.invoke(None, config)
    # 或者
    # graph.invoke(Command(resume="ok"), config)
else:
    print("审批拒绝，流程终止。")