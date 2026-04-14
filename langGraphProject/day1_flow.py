from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
import operator

# 1. 定义状态结构（简化版，不使用 Annotated）
class MyState(TypedDict):
    name: str  # 输入
    greeting: str  # 问候语
    history: Annotated[List[str], operator.add] # 历史记录列表，使用 operator.add 实现追加

# 2. 定义节点函数（返回完整状态或部分更新）
def node_receive(state: MyState) -> dict:
    """接收并保存名字"""
    print(f"[收到] 名字: {state['name']}")
    # 记录操作到历史
    log_entry = f"接收到名字：{state['name']}"
    # 返回部分更新
    return {
        "name": state["name"],
        "history": [log_entry]
    }

def node_greet(state: MyState) -> dict:
    """生成问候语"""
    greeting = f"Hello, {state['name']}! Welcome to LangGraph."
    print(f"[生成] {greeting}")
    # 记录操作到历史
    log_entry = f"生成问候语：{greeting}"
    return {
        "greeting": greeting,
        "history": [log_entry]
    }

def node_save_log(state: MyState) -> dict:
    """保存到日志（模拟持久化）"""
    print(f"[日志] 正在保存历史记录...")

    print(f"\n 当前历史记录（共 {len(state['history'])}条）：")
    for i, entry in enumerate(state['history'], 1):
        print(f"{i}. {entry}")

    # 模拟保存到文件或数据库
    log_entry = f"日志已保存 - 共 {len(state['history'])} 条记录"
    # 在实际应用中，这里可以写文件或数据库`
    # with open("conversation_log.txt", "a", encoding="utf-8") as f:
    #     f.write(f"{state['greeting']}\n")

    print(f"✅{log_entry}")
    return {"history": [log_entry]}

# 3. 构建图
builder = StateGraph(MyState)

# 添加节点
builder.add_node("receive", node_receive)
builder.add_node("greet", node_greet)
builder.add_node("save_log", node_save_log)

# 添加边
builder.set_entry_point("receive")
builder.add_edge("receive", "greet")
builder.add_edge("greet", "save_log")
builder.add_edge("save_log", END)

# 4. 编译运行
graph = builder.compile()

# 连续执行多次对话
conversations = ["Alice", "Bob", "Charlie"]
current_state = {"name": "", "history": []}

for name in conversations:
    print(f"\n{'=' * 40}")
    print(f"处理用户: {name}")
    print(f"{'=' * 40}")

    current_state["name"] = name
    current_state = graph.invoke(current_state)

    print(f"当前历史条数: {len(current_state['history'])}")

print(f"\n最终共 {len(current_state['history'])} 条历史记录")
# # 5. 执行
# initial_state = {
#     "name": "Alice",
#     "history": []  # 初始化为空列表
#  }
# result = graph.invoke(initial_state)
# print("\n最终状态:", result)

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# 假设 graph 是你已经构建好的 LangGraph 对象 (例如 graph = builder.compile())
# 1. 获取 Mermaid 格式的二进制图片数据
try:
    # draw_mermaid_png() 需要联网，因为它调用外部服务渲染
    img_data = graph.get_graph().draw_mermaid_png()

    # 2. 将数据保存为临时文件
    with open("temp_flow.png", "wb") as f:
        f.write(img_data)

    # 3. 使用 matplotlib 读取并显示图片
    img = mpimg.imread("temp_flow.png")
    plt.figure(figsize=(15, 10))  # 设置画布大小
    plt.imshow(img)
    plt.axis('off')  # 关闭坐标轴
    plt.show()

except Exception as e:
    print(f"渲染出错: {e}")
    # 如果上面失败，可以降级为打印 Mermaid 源码
    print(graph.get_graph().draw_mermaid())