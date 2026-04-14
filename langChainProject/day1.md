

```commandline
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv()

# 初始化模型 (使用 deepseek-chat 或 deepseek-reasoner)
llm = ChatDeepSeek(
    model="deepseek-chat", 
    temperature=0.7
)

response = llm.invoke("你好，我是 LangChain 初学者，请用一句话介绍你自己。")
print(response.content)

```
## LangSmith 追踪验证
### 运行代码
### 如果配置了 LangSmith Key，登录后台查看今天的 Trace。
确认能看到 deepseek-chat 的调用记录、Token 消耗和延迟