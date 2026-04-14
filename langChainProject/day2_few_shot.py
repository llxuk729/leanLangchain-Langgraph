## 少样本提示 (Few-Shot Prompting)
## 给模型看几个“示例”，让它模仿示例的逻辑（例如：提取情感并打分）。

from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

# from day2_chain import response

load_dotenv()

# 准备示例数据examples
# 每个实例包含inpt(用户说的话） 和output（期望的回答）
examples = [
    {
        "input": "这产品太棒了， 我简直离不开它！",
        "output": "情感: 正面 | 评分： 9.5/10"
    },
    {
        "input": "发货太慢了，而且包装都破了，体验极差。",
        "output": "情感：负面 | 评分：2.0/10"
    },
    {
        "input": "还行吧，无功无过，能用。",
        "output": "情感：中性 | 评分：5.0/10"
    }
]

# 创建示例模板（example prompt）
# 告诉模型： 这些是input 和output的格式
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 创建FewShot提示词组件
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

# 创建最终的主模板
# 包含： 系统指令 + 少样本示例 + 用户真实输入
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个情感分析专家。请参照上面的示例格式，分析用户输入的情感并打分。"),
    few_shot_prompt, #插入示例
    ("human", "{input}"), # 用户的真实输入
])

# 初始化模型并创建链
# 为什么 temperature=0？
# 分析任务
# 格式固定
# 不需要创造力
llm = ChatDeepSeek(model="deepseek-chat", temperature=0) # 分析任务温度设为 0 更稳定
chain = final_prompt | llm

# 测试新数据
test_inputs = [
"虽然有点贵，但是质量真的没得说，值得购买。",
    "我再也不会买这个东西了，简直是垃圾。",
    "屏幕很清晰，但是电池续航有点崩。"
]

print("--- 情感分析测试 ----\n")

for text in test_inputs:
    print(f"用户输入：: {text}")
    response = chain.invoke({"input": text})
    print(f"AI 分析： {response.content}\n")