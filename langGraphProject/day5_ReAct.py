from typing import List, Literal
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import  tool
from langchain_openai import ChatOpenAI
from langgraph.graph import  StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode # LangGraph 提供的预置工具节点
import os
from dotenv import load_dotenv


os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行
load_dotenv(verbose=True)

os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")

@tool
def get_weather(city: str):
    """查询指定城市的天气"""
    if '上海' in city:
        return "上海今天晴朗， 25度，微风"

    elif '北京' in city:
        return "北京今天多云，18度，有雾霾警告"
    return f"暂时无法查询{city}的天气"

llm = ChatOpenAI(model="deepseek-chat", temperature=0, base_url=os.getenv("DEEPSEEK_BASE_URL"), ).bind_tools([get_weather])

def call_llm(state: MessagesState):
    """
    这个节点负责调用 LLM。
    输入：当前的状态（包含消息历史）
    输出：更新后的状态（追加了 LLM 的回复）
    """
    messages = state["messages"]

    # 调用模型
    # 模型会根据 messages 和绑定的工具，决定是返回文本还是 tool_calls
    response = llm.invoke(messages)

    # 返回一个字典，LangGraph 会自动将其合并到 State 中
    # 这里我们更新了 messages 列表
    return { "messages": [response] }

def call_tool(state: MessagesState):
    """
    这个节点负责执行工具。
    输入：包含 LLM 工具调用指令的状态
    输出：更新后的状态（追加了工具的执行结果）
    """
    messages = state["messages"]
    last_message = messages[-1]

    # 获取工具调用的名称和参数
    # 注意：这里为了演示原理，我们简化处理，假设只有一个工具调用
    tool_call = last_message.tool_calls[0]
    tool_name = tool_call['name']
    tool_args = tool_call['args']
    tool_id = tool_call['id']

    # --- 执行逻辑 ---
    # 在实际的 ToolNode 中，这里会自动根据 name 找到对应的函数
    # 这里我们手动模拟一下
    if tool_name == 'get_weather':
        result = get_weather.invoke(tool_args)
    else:
        result = "未知工具"

    # --- 构造工具响应消息 ---
    # LangChain 使用 ToolMessage 来表示工具的执行结果
    from langchain_core.messages import ToolMessage
    tool_message = ToolMessage(content=result, tool_call_id=tool_id)

    return {"messages": [tool_message]}

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    """
        条件边函数：决定下一步去哪里
        """
    messages = state["messages"]
    last_message = messages[-1]

    if last_message.tool_calls:
        return 'tools'

    return '__end__'

builder = StateGraph(MessagesState)

builder.add_node('agent', call_llm)
builder.add_node('tools', call_tool)

builder.set_entry_point('agent')

builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "__end__": END
    }
)

builder.add_edge('tools', 'agent')

react_agent = builder.compile()

# 输入问题
inputs = {"messages": [HumanMessage(content="帮我查一下上海的天气")]}

# 运行
print("开始运行 ReAct Agent...")
for chunk in react_agent.stream(inputs, stream_mode="updates"):
    # stream_mode="updates" 可以让我们看到每个节点执行后的状态变化
    print("-" * 20)
    for node_name, update in chunk.items():
        print(f"节点 [{node_name}] 执行完毕:")
        # 打印最后一条消息的内容，方便查看
        last_msg = update['messages'][-1]
        print(f"  消息类型: {type(last_msg).__name__}")
        print(f"  消息内容: {last_msg.content}")
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
             print(f"  工具调用: {last_msg.tool_calls[0]['name']}")