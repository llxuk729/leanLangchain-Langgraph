# 单点循环处理（The Loop Pattern）
# 如果你是指在一个节点里“逐个”处理用户的反馈（比如用户说“不对，重写”，你就重写；
# 用户说“还是不对”，你就再重写），核心技巧是利用 while 循环 包裹 interrupt()
# 原理：
# 只要用户不给出“最终通过”的信号，节点就会不断更新状态并再次触发 interrupt，
# 从而在同一个节点内形成“修改-查看-修改”的循环
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict, total=False):
    topic: str
    draft: str
    status: str
    user_feedback: str


def initial_writer(state):
    topic = state['topic']
    print(f"🤖 [AI] 正在为主题 '{topic}' 撰写初稿...")
    draft = f"关于{topic}的初稿：这是第一版内容，比较简陋。"
    return {"draft": draft, "status": "editing"}


def editor_node(state):
    draft = state.get("draft", "")
    feedback = state.get("user_feedback")

    # 如果有反馈，处理它
    if feedback:
        if feedback == "APPROVE":
            print("✅ 用户已批准，结束修改。")
            return {"status": "approved"}
        elif feedback == "REJECT":
            print("🚫 用户拒绝，终止流程。")
            return {"status": "rejected"}
        else:
            print(f"🤖 [AI] 收到反馈：'{feedback}'，正在修改...")
            draft = f"{draft} [已根据'{feedback}'优化]"
            print(f"📝 新草稿内容: {draft}")
            # 清除 feedback
            state["user_feedback"] = None
            # 继续，但需要 interrupt
            # 我们不能在这里 interrupt，因为我们要保存 draft
            # 所以，我们更新 draft，然后 interrupt
            # 但 interrupt 会暂停，所以我们需要 return 来保存状态？
            # 不，我们可以在 interrupt 前更新状态
            # 但 interrupt 会暂停，状态不会保存，除非节点结束
            # 所以，我们必须让节点结束，然后图回到这里
            # 所以，我们 return 更新后的 draft，并清除 feedback
            # 然后图会回到这里，我们 interrupt
            pass

    # 如果没有反馈，或者反馈已处理，我们 interrupt
    print("\n" + "=" * 30)
    print(f"📝 当前草稿内容: {draft}")
    print("=" * 30)
    print("⏸️ 流程暂停，等待您的指令...")
    interrupt(value="等待用户确认或输入指令")

    # 恢复后，我们不做任何事，只是让图继续
    # 但我们需要图回到这里，所以我们应该 return 一个信号
    # 但 interrupt 恢复后，代码会继续，所以我们可以 return
    return {"user_feedback": None}


def final_node(state):
    print(f"🚀 [系统] 最终稿已发布: {state['draft']}")
    return {}


builder = StateGraph(State)
builder.add_node("writer", initial_writer)
builder.add_node("editor", editor_node)
builder.add_node("publisher", final_node)

builder.add_edge(START, "writer")
builder.add_edge("writer", "editor")
# 关键：editor 可以回到自己
builder.add_conditional_edges("editor", lambda state: "editor" if state.get("status") == "editing" else "publisher")
builder.add_edge("publisher", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "writing_task_01"}}
inputs = {"topic": "LangGraph 中断机制"}

print("=== 启动写作流程 ===")
graph.invoke(inputs, config)

print("\n--- 用户操作：要求内容更丰富 ---")
graph.invoke({"user_feedback": "请把内容写得更丰富一点"}, config)

print("\n--- 用户操作：要求语气更专业 ---")
graph.invoke({"user_feedback": "语气太随意了，请专业一点"}, config)

print("\n--- 用户操作：批准通过 ---")
graph.invoke({"user_feedback": "APPROVE"}, config)

print("\n=== 流程结束 ===")