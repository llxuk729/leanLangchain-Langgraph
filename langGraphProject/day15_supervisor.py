
from typing import Literal, Annotated, List, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from pydantic import BaseModel, Field
import operator
from dotenv import load_dotenv
import os

# 加载环境变量

os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行
load_dotenv(verbose=True)

os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")


# ========== 初始化 LLM ==========
llm = ChatOpenAI(model="deepseek-chat", temperature=0.7, base_url=os.getenv("DEEPSEEK_BASE_URL"), )

# ========== 定义智能体节点 ==========
# ========== 使用 TypedDict 定义状态（推荐） ==========
class SupervisorState(TypedDict):
    """主管模式的状态定义 - 使用 TypedDict"""
    messages: Annotated[List[BaseMessage], add_messages]
    next_step: Literal["researcher", "analyst", "writer", "FINISH"]
    research_data: dict
    analysis_data: dict
    final_report: str


# ========== 定义智能体节点 ==========

def researcher_node(state: SupervisorState) -> SupervisorState:
    """研究员：负责收集市场数据"""
    print("\n🔍 [研究员] 正在收集市场数据...")

    query = state["messages"][-1].content if state["messages"] else "市场报告"

    research_prompt = f"""
    你是市场研究员。请根据以下请求收集相关市场数据：
    请求: {query}

    请提供以下格式的市场数据：
    1. 市场规模和增长趋势
    2. 主要竞争对手
    3. 目标客户群体
    4. 关键市场驱动因素

    输出简洁的数据点，不要用Markdown格式。
    """

    response = llm.invoke([HumanMessage(content=research_prompt)])

    # 更新状态 - 使用字典方式
    new_state = state.copy()
    new_state["research_data"] = {"raw_data": response.content}
    new_state["next_step"] = "analyst"
    new_state["messages"].append(AIMessage(content=f"[研究员完成]\n{response.content}"))

    print(f"✅ [研究员] 数据收集完成")
    return new_state


def analyst_node(state: SupervisorState) -> SupervisorState:
    """分析师：负责分析数据并提取洞察"""
    print("\n📊 [分析师] 正在分析市场数据...")

    research_data = state["research_data"].get("raw_data", "")

    analysis_prompt = f"""
    你是市场分析师。请分析以下市场数据并提供洞察：

    原始数据：
    {research_data}

    请提供：
    1. 关键发现（3-5点）
    2. SWOT分析（优势、劣势、机会、威胁）
    3. 市场机会点
    4. 风险提示

    输出简洁的分析结果，不要用Markdown格式。
    """

    response = llm.invoke([HumanMessage(content=analysis_prompt)])

    new_state = state.copy()
    new_state["analysis_data"] = {"analysis": response.content}
    new_state["next_step"] = "writer"
    new_state["messages"].append(AIMessage(content=f"[分析师完成]\n{response.content}"))

    print(f"✅ [分析师] 分析完成")
    return new_state


def writer_node(state: SupervisorState) -> SupervisorState:
    """撰稿人：负责生成最终报告"""
    print("\n✍️ [撰稿人] 正在撰写市场报告...")

    research_data = state["research_data"].get("raw_data", "")
    analysis = state["analysis_data"].get("analysis", "")

    writer_prompt = f"""
    你是专业市场报告撰稿人。请基于以下内容生成一份专业的市场报告：

    研究数据：
    {research_data}

    分析结果：
    {analysis}

    报告要求：
    1. 标题：市场分析报告
    2. 结构：执行摘要、数据分析、洞察与建议、结论
    3. 语言专业但不晦涩
    4. 长度：300-500字

    直接输出报告内容，不要加额外说明。
    """

    response = llm.invoke([HumanMessage(content=writer_prompt)])
    report = response.content

    new_state = state.copy()
    new_state["final_report"] = report
    new_state["next_step"] = "FINISH"
    new_state["messages"].append(AIMessage(content=f"[报告完成]\n{report}"))

    print(f"✅ [撰稿人] 报告撰写完成")
    return new_state


def supervisor_node(state: SupervisorState) -> SupervisorState:
    """主管：决定下一步该做什么"""
    print("\n👔 [主管] 正在决定下一步行动...")
    print(f"   当前步骤: {state['next_step']}")

    if state["next_step"] == "FINISH":
        return state

    if state["next_step"] == "researcher":
        return researcher_node(state)
    elif state["next_step"] == "analyst":
        return analyst_node(state)
    elif state["next_step"] == "writer":
        return writer_node(state)

    return state


def should_continue(state: SupervisorState) -> Literal["supervisor", END]:
    """决定是否继续执行"""
    if state["next_step"] == "FINISH":
        print("\n🏁 [主管] 任务完成，报告已生成")
        return END
    return "supervisor"


def create_supervisor_graph():
    """创建主管模式的工作流图"""
    workflow = StateGraph(SupervisorState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.set_entry_point("supervisor")
    workflow.add_conditional_edges("supervisor", should_continue, {
        "supervisor": "supervisor",
        END: END
    })
    return workflow.compile()


def main():
    """运行主管模式示例"""
    print("=" * 60)
    print("🤖 市场报告生成系统 - 主管模式演示")
    print("=" * 60)

    graph = create_supervisor_graph()

    user_query = "请生成一份关于AI助手市场的分析报告，重点关注2024年的趋势"
    print(f"\n📝 用户请求: {user_query}")

    # 初始化状态 - 使用字典
    initial_state: SupervisorState = {
        "messages": [HumanMessage(content=user_query)],
        "next_step": "researcher",
        "research_data": {},
        "analysis_data": {},
        "final_report": ""
    }

    print("\n🚀 开始执行工作流...")

    # 方法1：使用 invoke 获取最终状态（推荐）
    try:
        final_state = graph.invoke(initial_state)

        print("\n" + "=" * 60)
        print("📄 最终市场报告")
        print("=" * 60)
        print(final_state["final_report"])
        print("=" * 60)

    except Exception as e:
        print(f"API调用失败: {e}")
        print("\n使用模拟版本...")




# ========== 流式版本（显示每步输出）==========

def main_streaming():
    """流式版本 - 可以看到每一步的输出"""
    print("=" * 60)
    print("🤖 流式主管模式演示")
    print("=" * 60)

    graph = create_supervisor_graph()

    user_query = "生成简短的市场报告"

    initial_state: SupervisorState = {
        "messages": [HumanMessage(content=user_query)],
        "next_step": "researcher",
        "research_data": {},
        "analysis_data": {},
        "final_report": ""
    }

    print("\n🚀 开始流式执行...\n")

    step_num = 0
    for output in graph.stream(initial_state):
        step_num += 1
        print(f"\n--- 步骤 {step_num} ---")

        # output 是字典，key是节点名，value是该节点的状态字典
        for node_name, state_dict in output.items():
            print(f"节点: {node_name}")
            if isinstance(state_dict, dict):
                print(f"当前步骤: {state_dict.get('next_step', 'N/A')}")
                if state_dict.get("final_report"):
                    print(f"报告已生成，长度: {len(state_dict['final_report'])} 字符")

    # 使用 invoke 获取最终结果
    print("\n" + "=" * 60)
    print("获取最终结果...")
    print("=" * 60)

    final_state = graph.invoke(initial_state)
    print("\n📄 最终报告:")
    print(final_state["final_report"])


if __name__ == "__main__":
    # 选择运行方式
    print("选择运行模式:")
    print("1. 使用 OpenAI API (需要配置API key)")
    print("2. 使用模拟数据（无需API）")

    choice = input("\n请输入选择 (1 或 2): ").strip()

    if choice == "1":
        try:
            main()
        except Exception as e:
            print(f"\n❌ API调用失败: {e}")
            print("请检查:")
            print("1. OPENAI_API_KEY 是否已设置")
            print("2. 网络连接是否正常")