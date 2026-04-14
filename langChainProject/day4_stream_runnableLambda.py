import asyncio
from typing import Dict, Any, Union
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage


# ==========================================
# 1. 定义自定义逻辑函数 (RunnableLambda 的核心)
# ==========================================

def preprocess_input(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    自定义处理函数：
    1. 接收上游传来的数据 (通常是一个字典，包含 'input' 或其他键)
    2. 统计用户输入的字数
    3. 如果超过 100 字，自动截断或添加警告提示
    4. 返回处理后的数据字典，传递给下一步
    """
    # 假设上游传递的是 {"question": "用户的问题..."}
    user_question = data.get("question", "")

    char_count = len(user_question)
    print(f"[预处理] 检测到输入字数: {char_count}")

    warning_msg = ""
    final_question = user_question

    if char_count > 100:
        warning_msg = "\n[系统警告]: 您的输入超过了 100 字限制，已自动截断至前 100 字。"
        final_question = user_question[:100]
        print("[预处理] 输入过长，已执行截断操作。")
    else:
        print("[预处理] 输入长度正常。")

    # 返回更新后的字典，保留原始数据以便后续可能需要，同时更新 'question' 和添加 'warning'
    return {
        "question": final_question,
        "original_length": char_count,
        "warning": warning_msg
    }


# ==========================================
# 2. 构建 LangChain 链 (LCEL)
# ==========================================

# 定义 Prompt 模板
# 注意：我们在模板中使用了 {warning} 变量，这样如果触发了警告，模型会知道上下文被修改了
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手。如果用户输入被截断，请根据截断后的内容回答，并忽略未发送的部分。"),
    ("human", "{warning}{question}")
])

# 初始化模型 (请确保设置了 OPENAI_API_KEY 环境变量，或替换为其他模型)
# 例如使用 DeepSeek: from langchain_deepseek import ChatDeepSeek
llm = ChatDeepSeek(model="deepseek-chat", streaming=True, temperature=0.7)

# 定义输出解析器
output_parser = StrOutputParser()

# 构建链式结构
# 流程:
# 1. 输入字典 ->
# 2. RunnableLambda (预处理逻辑) ->
# 3. Prompt 模板 (填充 {warning} 和 {question}) ->
# 4. LLM ->
# 5. 输出解析
chain = (
        RunnablePassthrough()  # 确保输入直接传给 lambda，或者可以直接从 {"question": ...} 开始
        | RunnableLambda(preprocess_input)
        | prompt_template
        | llm
        | output_parser
)


# ==========================================
# 3. 同步流式输出演示 (Sync Stream)
# ==========================================
def run_sync_stream():
    print("\n=== 开始同步流式输出测试 ===")

    # 构造一个超过 100 字的测试输入
    long_text = "这是一个非常长的问题，" + "它由很多重复的句子组成，" * 20 + "最后我想问今天天气怎么样？"
    input_data = {"question": long_text}

    print(f"用户输入预览: {long_text[:50]}... (总长度: {len(long_text)})")
    print("模型回答流式输出:")

    # stream() 方法会逐个生成 token
    for chunk in chain.stream(input_data):
        print(chunk, end="", flush=True)
    print("\n=== 同步测试结束 ===\n")


# ==========================================
# 4. 异步流式输出演示 (Async Stream)
# ==========================================
async def run_async_stream():
    print("\n=== 开始异步流式输出测试 ===")

    # 构造一个正常的短输入
    short_text = "你好，请介绍一下你自己。"
    input_data = {"question": short_text}

    print(f"用户输入: {short_text}")
    print("模型回答流式输出:")

    # astream() 是异步流式方法
    async for chunk in chain.astream(input_data):
        print(chunk, end="", flush=True)

    print("\n=== 异步测试结束 ===\n")


# ==========================================
# 5. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 运行同步示例
    try:
        run_sync_stream()
    except Exception as e:
        print(f"同步运行出错 (可能是 API Key 问题): {e}")

    # 运行异步示例
    try:
        asyncio.run(run_async_stream())
    except Exception as e:
        print(f"异步运行出错: {e}")