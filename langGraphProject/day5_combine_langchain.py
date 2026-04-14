from typing import List, Literal
from langchain_core.messages import HumanMessage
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
def search(query: str):
    """模拟一个搜索工具"""
    if "上海" in query.lower():
        return "上海现在30度， 有雾"
    return "现在是35度， 阳光明媚"

# 3. 初始化 LangChain 模型 (ChatModel) 并绑定工具
tools = [search]

# 使用 bind_tools 让模型知道有哪些工具可以调用
model = ChatOpenAI(model="deepseek-chat",base_url=os.getenv("DEEPSEEK_BASE_URL"), temperature=0).bind_tools(tools)

# 4. 定义 LangGraph 的节点函数
def call_model(state: MessagesState):
    """这个节点负责调用LLM进行思考"""
    messages = state['messages']
    response = model.invoke(messages)
    # 返回一个字典来更新全局状态中的 'messages' 字段
    return { "messages": [response] }

# 5. 定义条件逻辑函数
def should_continue(state: MessagesState) -> Literal["tools", END]:
    """这个函数决定下一步是调用工具还是结束"""
    messages = state['messages']
    last_message = messages[-1]
    # 如果 LLM 的回复中包含工具调用指令，则路由到 'tools' 节点
    if last_message.tool_calls:
        return 'tools'
    # 否则，流程结束
    return END

workflow = StateGraph(MessagesState)

# 添加节点：一个用于调用模型，一个用于执行工具
workflow.add_node('agent', call_model)
workflow.add_node('tools', ToolNode(tools))


# 设置入口点，从 'agent' 节点开始
workflow.set_entry_point('agent')

# 添加条件边：根据 should_continue 的判断决定下一步
workflow.add_conditional_edges('agent', should_continue)

# 添加普通边：工具执行完毕后，返回 'agent' 节点进行下一轮思考
workflow.add_edge('tools', 'agent')

graph = workflow.compile()

final_state = graph.invoke(
    {
        "messages": [HumanMessage(content="上海的天气怎么样？")]
    }
)

print(final_state['messages'][-1].content)