import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
load_dotenv(verbose=True)
os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")

# ========== 定义工具 ==========
@tool
def calculator(expression: str) -> str:
    """计算数学表达式。输入如 '2+3' 或 '10*5'"""
    try:
        allowed = set("0123456789+-*/().% ")
        if not all(c in allowed for c in expression):
            return "错误：表达式包含非法字符"
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"

@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气。"""
    # 这里只是模拟，实际应调用天气API
    return f"{city} 现在是晴天，25摄氏度。"

@tool
def search_web(query: str) -> str:
    """模拟网络搜索（实际可替换为真实搜索API）"""
    knowledge = {
        "langchain": "LangChain是构建LLM应用的框架",
        "react": "ReAct是Reasoning+Acting的AI范式",
        "ai agent": "AI Agent能自主决策和调用工具",
    }
    for key, value in knowledge.items():
        if key.lower() in query.lower():
            return value
    return f"关于'{query}'的搜索结果：未找到相关信息"


# ========== 结构化输出（V1.0 新特性）==========
class MathAnswer(BaseModel):
    """数学答案的结构化输出格式"""
    expression: str = Field(description="原始数学表达式")
    result: float = Field(description="计算结果")
    steps: List[str] = Field(description="计算步骤", default_factory=list)


# ========== 自定义中间件（V1.0 核心特性）==========
from langchain.agents.middleware import AgentMiddleware
from typing import Callable, Any
from langchain.messages import  AIMessage
from langgraph.checkpoint.memory import  InMemorySaver
from langchain.agents.middleware.types import ModelResponse, ModelRequest

# 1. 定义一个自定义中间件：脏话过滤器
class BadWordFilter(AgentMiddleware):
    def before_model(self, state, runtime):
        last_message = state["messages"][-1].content
        if "傻瓜" in last_message:
            # 如果检测到脏话，直接返回提示并结束本次调用
            return {
                "messages": state["messages"] + [AIMessage(content="请文明用语哦！")],
                "jump_to": "end"
            }
        return None # 否则，正常放行
# 2. 创建带记忆的检查点保存器
memory = InMemorySaver()

class LoggingMiddleware(AgentMiddleware):
    """记录 Agent 执行过程的中间件"""

    def before_model(self, state: Any, runtime: Any) -> Any:
        print(f"📝 [Middleware] 准备调用模型...")
        return None

    def after_model(self, state: Any, runtime: Any) -> Any:
        print(f"📝 [Middleware] 模型调用完成")
        return None


def run_real_agent():
    """使用真实 LLM 的 V1.0 Agent"""

    # 初始化模型
    model = ChatOpenAI(
        model="deepseek-chat",
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0
    )

    # 创建 Agent（V1.0 标准方式）
    agent = create_agent(
        model=model,
        tools=[calculator, search_web, get_weather],
        system_prompt="""你是一个智能助手, 你是一个友善的聊天机器人。
- 当用户询问数学问题时，使用 calculator 工具计算
- 当用户询问概念或知识时，使用 search_web 工具
- 当用户查询天气时，使用get_weather工具
- 回答问题要简洁、准确
- 如果无法确定答案，诚实告知用户""",
        # 可选：添加中间件
        middleware=[  BadWordFilter()],
        checkpointer=memory, # 启用记忆
        # 可选：结构化输出
        # response_format=MathAnswer,
    )

    # 执行任务
    queries = [
        "计算 123 * 456 等于多少？",
        # "什么是 LangChain？",
        "南昌今天天气怎么样？",
        "你这个傻瓜"
    ]

    # 5. 调用 Agent (正常对话，并展示记忆能力)
    config = {"configurable": {"thread_id": "my-conversation"}}  # 指定线程ID

    for query in queries:
        print("\n" + "=" * 60)
        print(f"👤 用户: {query}")
        print("=" * 60)

        # V1.0 直接 invoke
        result = agent.invoke({
            "messages": [{"role": "user", "content": query}]
        }, config=config)

        # 提取回答
        if "messages" in result:
            response = result["messages"][-1]
            content = response.content if hasattr(response, 'content') else str(response)
            print(f"🤖 助手: {content}")

        # # 如果有结构化输出
        if "structured_response" in result:
            print(f"📊 结构化输出: {result['structured_response']}")

# 运行
run_real_agent()