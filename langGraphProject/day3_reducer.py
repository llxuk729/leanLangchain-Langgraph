import time
import random
from typing import Annotated, List
from typing_extensions import TypedDict
from operator import add

# LangGraph 核心组件
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


# ==========================================
# 1. 定义状态 (State Definition)
# ==========================================
class AgentState(TypedDict):
    # 消息列表：使用 add_messages Reducer
    # 作用：自动追加消息，并根据 ID 去重/更新
    messages: Annotated[List, add_messages]

    # 调试日志：使用 operator.add Reducer
    # 作用：简单的列表追加，用于记录各个节点的执行轨迹
    logs: Annotated[List[str], add]

    # 错误计数：使用 operator.add Reducer
    # 作用：数值累加
    error_count: Annotated[int, add]


# ==========================================
# 2. 定义节点 (Nodes)
# ==========================================

def search_engine_node(state: AgentState):
    """模拟一个耗时的搜索节点"""
    print("🔍 [搜索引擎节点] 开始搜索...")
    time.sleep(1)  # 模拟耗时

    # 模拟返回的消息
    search_result = AIMessage(content="搜索结果显示：LangGraph 是基于图的状态机框架。", name="SearchEngine")

    # 模拟返回的日志
    log_entry = "[搜索引擎] 查询关键词：LangGraph Reducer"

    # 返回部分状态更新
    # 注意：我们不需要手动合并旧状态，Reducer 会自动处理
    return {
        "messages": [search_result],
        "logs": [log_entry]
    }


def database_node(state: AgentState):
    """模拟一个数据库查询节点"""
    print("🗄️ [数据库节点] 查询数据...")
    time.sleep(1)  # 模拟耗时

    db_result = AIMessage(content="数据库记录：用户上次询问过类似问题。", name="Database")
    log_entry = "[数据库] 查询状态：成功"

    return {
        "messages": [db_result],
        "logs": [log_entry]
    }


def flaky_node(state: AgentState):
    """模拟一个可能出错的节点，用于演示数值累加"""
    print("⚙️ [辅助节点] 检查系统状态...")

    # 随机模拟错误
    has_error = random.choice([True, False])

    if has_error:
        print("   -> 发生了一个非致命错误")
        return {
            "logs": ["[辅助节点] 警告：检测到延迟"],
            "error_count": 1  # Reducer 会自动把它加到总数上
        }
    else:
        return {
            "logs": ["[辅助节点] 状态正常"]
        }


def final_response_node(state: AgentState):
    """汇聚节点：查看所有收集到的信息并生成最终回答"""
    print("🤖 [最终回答节点] 汇总信息...")

    # 此时，state['messages'] 应该包含 HumanMessage + SearchEngine 消息 + Database 消息
    # state['logs'] 应该包含所有节点的日志
    # state['error_count'] 应该是所有错误之和

    final_answer = AIMessage(
        content=f"根据搜索结果和数据库记录，我为你总结了答案。（共收集 {len(state['messages'])} 条消息，{len(state['logs'])} 条日志）")

    return {
        "messages": [final_answer],
        "logs": ["[最终节点] 任务完成"]
    }


# ==========================================
# 3. 构建图 (Build Graph)
# ==========================================

# 初始化构建器
builder = StateGraph(AgentState)

# 添加节点
builder.add_node("search", search_engine_node)
builder.add_node("database", database_node)
builder.add_node("flaky", flaky_node)
builder.add_node("final", final_response_node)

# 定义边 (Edges)
# 入口点
builder.set_entry_point("search")

# 并行分支：search -> database 和 search -> flaky
# 注意：这里演示的是顺序执行，如果要演示并发，通常需要在调用时处理，
# 或者在更复杂的图中使用 Send API。
# 为了简单演示 Reducer 的合并，我们让它们串行执行，效果是一样的。
builder.add_edge("search", "database")
builder.add_edge("database", "flaky")
builder.add_edge("flaky", "final")

# 结束点
builder.add_edge("final", END)

# 编译图
app = builder.compile()

# ==========================================
# 4. 运行与观察 (Run & Observe)
# ==========================================

if __name__ == "__main__":
    print("--- 🚀 开始运行 LangGraph 状态合并演示 ---\n")

    # 初始输入
    initial_input = {
        "messages": [HumanMessage(content="请帮我查一下 LangGraph 的 Reducer 怎么用？")],
        "logs": [],
        "error_count": 0
    }

    # 调用图
    # stream 模式可以让我们看到每一步的状态变化
    for output in app.stream(initial_input, stream_mode="updates"):
        # output 是一个字典，例如：{'node_name': {'messages': [...], 'logs': [...]}}

        # 我们可以从字典中取出节点名称
        node_name = list(output.keys())[0]
        node_data = output[node_name]

        print(f"\n--- 节点 '{node_name}' 执行完毕，返回的更新数据 ---")
        print(node_data)

    print("\n--- ✅ 最终完整状态 ---")
    # 获取最终状态（这里简单起见，我们只打印最后一次更新，实际使用中通常维护一个累积状态）
    # 在真实场景中，你会维护一个全局 state 变量。