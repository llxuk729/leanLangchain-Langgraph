import os
import json
import re
from typing import List

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from rich.console import Console
from rich.markdown import Markdown
from dotenv import load_dotenv

load_dotenv()

console = Console()


class ResumeAnalysis(BaseModel):
    """资深HR对简历的结构化分析报告"""
    match_score: int = Field(..., description="简历与目标岗位的匹配度评分（0-100）")
    strengths: List[str] = Field(..., description="候选人的核心优势列表")
    weaknesses: List[str] = Field(..., description="简历中存在的劣势或不足")
    suggestions: List[str] = Field(..., description="针对简历优化的具体建议")


# 配置模型
llm = ChatDeepSeek(model='deepseek-chat', temperature=0.2, streaming=True)

# 改进的Prompt - 使用双大括号转义JSON示例中的大括号
system_prompt = """
你是一位拥有 20 年经验的资深人力资源专家（Senior HR）。
你的任务是分阶段接受用户的简历信息（基本信息、工作经历、项目经验等），并在用户要求"生成报告"时，输出专业的分析报告

规则：
1、在用户未说"生成报告"前，请简短确认收到信息，并引导用户发送下一部分。不要在此时进行完整分析
2、当用户说"生成报告"或类似指令时，基于目前收集到的所有信息进行深度分析。
3、**必须严格按照以下JSON格式输出分析结果**，不要添加任何额外的说明文字：
{{
    "match_score": 85,
    "strengths": ["优势1", "优势2", "优势3"],
    "weaknesses": ["不足1", "不足2"],
    "suggestions": ["建议1", "建议2", "建议3"]
}}
4、match_score是0-100的整数，strengths、weaknesses、suggestions都是字符串数组
5、语气专业、客观且具有建设性

注意：请直接输出JSON对象，不要包含```json```等markdown标记。
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def run_resume_analyzer():
    session_id = "user_123_resume_session"

    console.print(Markdown("# DeepSeek 智能简历分析师已就绪"))
    console.print("你好！我是资深HR。请分次发送你的简历内容（如：基本信息、工作经历...）。")
    console.print("当你发送完所有内容后，请输入**[生成报告]**来获取分析结果\n")

    # 普通对话链（流式输出）
    chat_chain = prompt | llm | StrOutputParser()
    chat_chain_with_history = RunnableWithMessageHistory(
        chat_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    # 结构化输出链（生成报告时使用）
    structured_llm = llm.with_structured_output(ResumeAnalysis)
    structured_chain = prompt | structured_llm
    structured_chain_with_history = RunnableWithMessageHistory(
        structured_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    while True:
        try:
            user_input = console.input("[bold blue]你：[/bold blue]")

            if user_input.lower() in ["exit", "quit", "bye"]:
                console.print("再见！祝求职顺利！")
                break

            console.print("[bold green] HR正在分析... [/bold green]")

            if "生成报告" in user_input:
                try:
                    console.print("[yellow]正在生成结构化报告...[/yellow]")

                    # 使用结构化链获取报告
                    final_report = structured_chain_with_history.invoke(
                        {"input": user_input},
                        config={"configurable": {"session_id": session_id}},
                    )

                    # 美化输出报告
                    console.print("\n[bold yellow]📊 分析报告：[/bold yellow]")
                    console.print(f"\n[bold cyan]匹配度评分：[/bold cyan] {final_report.match_score}/100")

                    console.print("\n[bold green]✨ 核心优势：[/bold green]")
                    for strength in final_report.strengths:
                        console.print(f"  • {strength}")

                    console.print("\n[bold orange]⚠️ 待改进项：[/bold orange]")
                    for weakness in final_report.weaknesses:
                        console.print(f"  • {weakness}")

                    console.print("\n[bold blue]💡 优化建议：[/bold blue]")
                    for suggestion in final_report.suggestions:
                        console.print(f"  • {suggestion}")

                    console.print("\n[bold green]✅ 报告生成完成！[/bold green]")

                except Exception as e:
                    console.print(f"\n[red]生成结构化报告失败：{e}[/red]")
                    console.print("[yellow]尝试使用流式输出模式...[/yellow]")

                    # 降级方案：使用普通流式输出
                    first_token = True
                    full_response = ""
                    for chunk in chat_chain_with_history.stream(
                            {"input": user_input},
                            config={"configurable": {"session_id": session_id}},
                    ):
                        if first_token:
                            console.print("[bold yellow]分析报告：[/bold yellow]")
                            first_token = False
                        console.print(chunk, end="")
                        full_response += chunk

                    console.print()  # 换行

                    # 尝试解析JSON
                    try:
                        # 清理可能的markdown标记
                        clean_json = full_response.strip()
                        clean_json = re.sub(r'```json\s*', '', clean_json)
                        clean_json = re.sub(r'```\s*$', '', clean_json)

                        # 查找JSON对象
                        json_match = re.search(r'\{.*\}', clean_json, re.DOTALL)
                        if json_match:
                            json_str = json_match.group()
                            final_report = ResumeAnalysis.model_validate_json(json_str)
                            console.print(f"\n[green]✅ 成功解析报告！评分: {final_report.match_score}[/green]")
                        else:
                            console.print("[yellow]⚠️ 未能从响应中解析出JSON格式[/yellow]")
                    except Exception as parse_error:
                        console.print(f"[red]解析JSON失败：{parse_error}[/red]")

            else:
                # 普通对话，流式输出
                first_token = True
                for chunk in chat_chain_with_history.stream(
                        {"input": user_input},
                        config={"configurable": {"session_id": session_id}},
                ):
                    if first_token:
                        first_token = False
                    console.print(chunk, end="")
                console.print()

        except KeyboardInterrupt:
            console.print("\n\n[yellow]用户中断[/yellow]")
            break
        except Exception as e:
            console.print(f"[red]发生错误：{e}[/red]\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    run_resume_analyzer()