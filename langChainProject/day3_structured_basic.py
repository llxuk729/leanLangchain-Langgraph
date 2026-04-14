# 基础版：提取 UserProfile

from pydantic import BaseModel, Field
from typing import List
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv

load_dotenv()

# 定义Pydantic 模型（schema）
# 这就是我们要让AI返回的“格式说明书”

class UserProfile(BaseModel):
    '''用户的个人档案信息'''
    name: str = Field(description="用户的真实姓名")
    age: int = Field(description="用户的年龄，必须是整数")
    tags: List[str] = Field(description="用户的兴趣爱好或标签列表")
    bio: str = Field(description="一句话自我介绍")

# 初始化模型
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.1
)

# 绑定结构化输出
# 这一步告诉模型：你的输出必须符合 UserProfile 的 JSON 格式
structured_llm = llm.with_structured_output(UserProfile)

# 准备一段混乱的非结构化文本
messy_text =  """
大家好，我叫张伟。今年28岁了。
我平时特别喜欢打篮球，也爱写代码，周末还会去爬山。
简单来说，我是一个热爱运动和技术的程序员。
"""

print("输入文本：")
print(messy_text)
print("\n 正在调用deepseek 进行结构化提取---\n")

# 调用模型
result: UserProfile = structured_llm.invoke(messy_text)

print("提取结果（python对象）：")
print(f"类型：{type(result)}")
print(f"姓名：{result.name}")
print(f"年龄:{result.age} (类型）：{type(result.age)})")
print(f"兴趣标签：:{result.tags}")
print(f"简介:{result.bio}")

# 转换为字典（如果存数据库）
data_dict = result.model_dump()
print("\n 转换为字典格式：")
print(data_dict)