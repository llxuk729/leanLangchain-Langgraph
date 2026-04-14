from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

@tool
def simple_calculator(expression: str) -> float:
    """计算数学表达式的结果"""
    return eval(expression)

tools = [simple_calculator]
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手，请使用工具回答问题。"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_agent(
    llm,
    tools=tools,
    system_prompt="你是一个乐于助人的助手，请使用工具回答问题"
)



query = "帮我算一下 125 乘以 8 等于多少？"

result = agent.invoke({
    "messages": [
        { "role": "user",
          "content": query}
    ]
})

def print_user_input(messages):
    for msg in messages:
        if isinstance(msg, HumanMessage):
            print("用户输入：", msg.content)

ai_msg = result["messages"][-1]
print("\n ---正在生成最终回答---")
print_user_input(result["messages"])
print(f"最终回答：{ai_msg.content}")