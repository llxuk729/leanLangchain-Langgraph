# 进阶版：复杂嵌套结构 (简历分析)
# 目标：处理更复杂的场景，包含嵌套对象（工作经历）和枚举限制（技能等级）

from pydantic import BaseModel, Field
from typing import Optional, List, Literal, Tuple
from langchain_deepseek import ChatDeepSeek

from dotenv import load_dotenv

# from day3_structured_basic import structured_llm

load_dotenv()

# 定义子模型： 工作经历
class WorkExperience(BaseModel):
    company: str = Field(description="公司名称")
    role: str = Field(description="担任职位")
    start_year: int = Field(description="开始年份")
    end_year: Optional[int] = Field(description="结束年份，如果是'至今'则为 null")
    key_achievements: List[str] = Field(description="主要成就列表，最多3项")

# 定义主模型： 完整建立
class ResumeData(BaseModel):
    full_name: str = Field(description="全名")
    email: str = Field(description="电子邮箱地址")
    years_of_experience: int = Field(description="总工作年限")

    # 使用 Literal 限制只能选这几个值，防止 AI 瞎编
    skill_level: Literal["Junior", "Mid-Level", "Senior", "Expert"] = Field(
        description="根据简历内容评估的技能等级"
    )

    work_history: List[WorkExperience] = Field(description="工作经历列表")
    summary: str = Field(description="专业的个人总结")

# 初始化模型并绑定结构
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
structured_llm = llm.with_structured_output(ResumeData)

# 模拟一段真实的简历文本
resume_text = """
个人简历
姓名：李娜
邮箱：lina.dev@example.com

个人总结：
拥有7年全栈开发经验，擅长构建高并发系统。曾在多家知名互联网公司任职。

工作经历：
1. 腾讯科技 (2019 - 至今)
   职位：高级后端工程师
   成就：
   - 重构了核心支付网关，吞吐量提升300%
   - 带领5人团队完成了微服务迁移
   - 获得了年度优秀员工奖

2. 阿里巴巴 (2016 - 2019)
   职位：Java 开发工程师
   成就：
   - 参与了双11大促系统的稳定性保障
   - 开发了内部监控工具，被多个部门采用
"""

print("正在分析建立---\n")

try:
    # 调用
    resume_obj: ResumeData = structured_llm.invoke(resume_text)

    #展示结果
    print(f"候选人：{resume_obj.full_name} ({resume_obj.email})")
    print(f"评估等级：{resume_obj.skill_level}")
    print(f"工作年限{resume_obj.years_of_experience}年")
    print(f"总结：{resume_obj.summary}\n")

    print("工作经历详情:")
    for i, job in enumerate(resume_obj.work_history, 1):
        print(f"[{i}] {job.company} - {job.role} - {job.start_year} - {job.end_year or '至今'}")
        for achievement in job.key_achievements:
            print(f"     - {achievement}")

except Exception as e:
    print(f"❌ 解析失败: {e}")
    # 如果失败，通常是因为模型没遵循格式，但在 with_structured_output 中很少见