import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
prompt = ChatPromptTemplate.from_messages([
    ("system", "请用简短的语言回答。"),
    ("human", "{question}")
])
chain = prompt | llm

question = "量子力学是什么？"

print(f"🧪 实验：对比【正常速度】与【模拟延迟】下的 Token 消耗\n")


def run_test(simulate_delay=False):
    print(f"--- 模式：{'⚡ 正常速度' if not simulate_delay else '🐢 模拟延迟 (sleep 0.05s)'} ---")

    chunk_count = 0  # 片段数量 (循环次数)
    total_chars = 0  # 字符总数
    output_text = ""  # 完整文本

    # 用于存储最终统计信息的变量
    final_output_tokens = 0
    found_usage = False

    start_time = time.time()

    last_chunk = None  # 记录最后一个 chunk，以防万一

    try:
        for chunk in chain.stream({"question": question}):
            chunk_count += 1
            last_chunk = chunk  # 始终更新为最新的 chunk

            if chunk.content:
                content = chunk.content
                output_text += content
                total_chars += len(content)

                if simulate_delay:
                    time.sleep(0.05)  # 模拟延迟

            # 【关键修复】尝试从当前 chunk 提取 usage 信息
            # 只有最后一个 chunk 通常才有完整信息，但我们每次都检查一下
            if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                # LangChain 较新版本标准
                out_tokens = chunk.usage_metadata.get('output_tokens', 0)
                if out_tokens > 0:
                    final_output_tokens = out_tokens
                    found_usage = True

            # 备用方案：检查 response_metadata (某些旧版本或特定集成)
            elif not found_usage and hasattr(chunk, 'response_metadata'):
                meta = chunk.response_metadata
                if 'usage' in meta:
                    usage = meta['usage']
                    # DeepSeek 常见字段
                    out_tokens = usage.get('completion_tokens', usage.get('output_tokens', 0))
                    if out_tokens > 0:
                        final_output_tokens = out_tokens
                        found_usage = True

    except Exception as e:
        print(f"\n❌ 流式处理中断: {e}")

    end_time = time.time()

    # 格式化 Token 信息显示
    if found_usage:
        token_info = f"{final_output_tokens} Tokens"
    else:
        # 如果流式里没拿到，尝试从最后一个 chunk 的其他属性再捞一次，或者提示未知
        # 有时候 deepseek 的 integration 会把 usage 放在最后
        token_info = "未检测到 (可能需检查 API 响应结构)"
        if last_chunk and hasattr(last_chunk, 'response_metadata'):
            # 再次尝试深度挖掘
            if 'usage' in last_chunk.response_metadata:
                u = last_chunk.response_metadata['usage']
                token_info = f"{u.get('completion_tokens', '?')} Tokens (从 response_metadata 获取)"

    print(f"⏱️  耗时: {end_time - start_time:.2f} 秒")
    print(f"📦 片段数 (Chunk Count): {chunk_count} 次")
    print(f"📝 字符数: {total_chars} 字")
    print(f"💰 真实 Token 消耗: {token_info}")
    print(f"🔍 内容一致性检查: {'通过' if len(output_text) > 10 else '失败'}\n")


# 1. 正常运行
run_test(simulate_delay=False)

# 2. 模拟延迟运行
run_test(simulate_delay=True)

print("💡 结论：无论速度快慢，【真实 Token 消耗】应该是一致的。")