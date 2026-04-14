## LCEL 串联 (Chain)
## 使用 | 符号将 模板 和 模型 连成一条链，这是 LangChain 的核心写法。

from pydoc_data.topics import topics

from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.5)

#定义模版
template = ChatPromptTemplate.from_messages([
    ("system", "你是一个创意写作助手，请用{style}的风格写一段关于{topic}的短文，不超过50字"),
    ("human", "请开始创作： {topic}")
])

# 创建链条（chain）
# 语法： prompt | model
# 这意味着：输入数据 -》 填入prompt -> 发送给model -》 输出结果
chain = template | llm

# 调用链条
topics = [
    {"style": "武侠风", "topic": "程序员写代码"},
    {"style": "新闻播报风", "topic": "猫咪偷吃鱼"},
    {"style": "莎士比亚风格", "topic": "周一早晨起床"}
]

print("--- 开始批量创作 --- \n")
for item in topics:
    print(f"风格：{item['style']} | 主题：{item['topic']}")
    # invoke 会自动把字典填入模板，然后传给模型
    response = chain.invoke(item)

    print(f"内容：{response.content}\n")
    print("-" * 30)