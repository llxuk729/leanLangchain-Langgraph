from langchain_classic.chains.question_answering.map_reduce_prompt import messages
from langchain_core.tools import  tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
from langchain_core.messages import  HumanMessage
import os
load_dotenv()

@tool
def get_current_weather(location: str, unit: str="摄氏度") -> str:
    """获取制定位置的当前天气状况

    Args:
        location: 城市名称
        unit: 温度单位
    """

    return f"{location}今天天气晴朗， 气温25{unit}, 微风"

@tool
def simple_calculator(expression: str) -> float:
    """计算数学表达式的结果。

    这是一个简单的计算器工具，用于处理加减乘除运算。

    Args:
        expression: 数学表达式字符串，例如 "2 + 2", "10 * 5"。
    """
    try:
        return eval(expression)
    except Exception as e:
        return f"计算错误：{e}"

tools = [get_current_weather, simple_calculator]

print("工具定义完成")
print(f"工具名称：{[t.name for t in tools]}")



llm = ChatDeepSeek(model='deepseek-chat', temperature=0)

llm_with_tools = llm.bind_tools(tools)

query = "帮我算一下 125 乘以 8等于多少？"
messages = [HumanMessage(query)]

ai_msg = llm_with_tools.invoke(messages)

print("--- LLM 的原始响应 ---")
print(ai_msg)

if ai_msg.tool_calls:
    print("\n ---检测到工具调用")
    for tool_call in ai_msg.tool_calls:
        print(f"工具名称： {tool_call['name']}")
        print(f"调用参数: {tool_call['args']}")
        print(f"调用ID: {tool_call['id']}")  # 用于后续将结果返回给 LLM
else:
    print("\n--- 未检测到工具调用，LLM 直接回答了 ---")
    print(ai_msg.content)

if ai_msg.tool_calls:
    tool_call = ai_msg.tool_calls[0]
    tool_name = tool_call['name']
    tool_args = tool_call['args']
    tool_call_id = tool_call['id']

    result = ""
    if tool_name == 'simple_calculator':
        result = simple_calculator.invoke(tool_args)
        print(f"\n 工具执行结果： {result}")


    from langchain_core.messages import  ToolMessage

    tool_message = ToolMessage(content=str(result), tool_call_id=tool_call_id)

    messages.extend([ai_msg, tool_message])

    print("\n ---正在生成最终回答---")
    final_response = llm_with_tools.invoke(messages)
    print(f"最终回答： {final_response.content}")