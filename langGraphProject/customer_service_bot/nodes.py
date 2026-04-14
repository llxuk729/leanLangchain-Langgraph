from http.client import responses
from typing import List, Literal, Optional
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import  tool
from langchain_openai import ChatOpenAI
from langgraph.graph import  StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode # LangGraph 提供的预置工具节点
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import  PydanticOutputParser, BaseOutputParser
from pydantic import BaseModel,Field
from .state import CustomerState, Emotion, Intent
import json
import re

load_dotenv(verbose=True)


os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行

os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")

# 初始化LLM
llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0,
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

# ============ 分析结果模型 ============
class AnalysisResult(BaseModel):
    emotion: Emotion = Field(description="用户情绪")
    intent: Intent = Field(description="用户意图")
    sentiment_score: float = Field(description="情绪分数，范围-1到1")
    confidence: Optional[float] = Field(default=0.8, description="分析置信度，默认0.8")


# ============ 宽松解析器 ============
class LenientAnalysisParser(BaseOutputParser[AnalysisResult]):
    """宽松的解析器，能处理缺失字段和格式问题"""

    def parse(self, text: str) -> AnalysisResult:
        try:
            # 清理文本
            text = text.strip()

            # 尝试提取JSON
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group()

            # 解析JSON
            data = json.loads(text)

            # 处理枚举值（可能带引号）
            emotion_value = data.get("emotion", "neutral")
            if isinstance(emotion_value, str):
                emotion_value = emotion_value.strip('"')

            intent_value = data.get("intent", "aftersale")
            if isinstance(intent_value, str):
                intent_value = intent_value.strip('"')

            return AnalysisResult(
                emotion=Emotion(emotion_value),
                intent=Intent(intent_value),
                sentiment_score=float(data.get("sentiment_score", 0.0)),
                confidence=float(data.get("confidence", 0.8))
            )
        except Exception as e:
            print(f"解析失败: {e}, 原始文本: {text}")
            # 返回默认值
            return AnalysisResult(
                emotion=Emotion.NEUTRAL,
                intent=Intent.AFTERSALE,
                sentiment_score=0.0,
                confidence=0.5
            )


# ============ 降级分析 ============
def fallback_analysis(state: CustomerState) -> CustomerState:
    """降级分析：使用简单规则判断"""

    message_lower = state["user_message"].lower()

    # 情绪判断
    angry_keywords = ["生气", "愤怒", "垃圾", "差劲", "投诉", "气死", "失望", "糟糕", "恶心"]
    sad_keywords = ["难过", "伤心", "郁闷", "烦", "唉", "无语"]

    if any(kw in message_lower for kw in angry_keywords):
        state["emotion"] = Emotion.ANGRY
        state["sentiment_score"] = -0.8
        state["need_senior_agent"] = True
        state["routing_reason"] = "规则匹配：检测到愤怒关键词"
    elif any(kw in message_lower for kw in sad_keywords):
        state["emotion"] = Emotion.FRUSTRATED
        state["sentiment_score"] = -0.5
        state["need_senior_agent"] = True
    else:
        state["emotion"] = Emotion.NEUTRAL
        state["sentiment_score"] = 0.0
        state["need_senior_agent"] = False

    # 意图判断
    if any(kw in message_lower for kw in ["买", "价格", "功能", "介绍", "多少钱", "怎么样"]):
        state["intent"] = Intent.PRESALE
    elif any(kw in message_lower for kw in ["退货", "换货", "维修", "物流", "快递", "坏了"]):
        state["intent"] = Intent.AFTERSALE
    elif any(kw in message_lower for kw in ["投诉", "差评", "不满", "服务差", "态度"]):
        state["intent"] = Intent.COMPLAINT
    else:
        state["intent"] = Intent.AFTERSALE

    state["need_human"] = False
    state["current_node"] = "analyze"

    print(f"⚠️ 使用降级分析 - 情绪:{state['emotion']}, 意图:{state['intent']}")

    return state


# ============ 节点1: 情绪和意图分析节点 ============
async def analyze_node(state: CustomerState) -> CustomerState:
    """分析用户消息的情绪和意图"""

    # prompt = ChatPromptTemplate.from_messages([
    #     ("system", """你是一个客服系统的分析专家。分析用户消息，返回JSON格式结果。
    #
    #     必须包含字段：
    #     - emotion: neutral(中性)/happy(开心)/angry(愤怒)/frustrated(沮丧)/sad(悲伤)
    #     - intent: presale(售前咨询)/aftersale(售后问题)/complaint(投诉)
    #     - sentiment_score: -1到1的数字，-1最负面，1最正面
    #     - confidence: 0到1的数字，表示置信度
    #
    #     示例输出：{"emotion": "neutral", "intent": "presale", "sentiment_score": 0.5, "confidence": 0.9}
    #
    #     注意：只返回JSON，不要有其他内容。"""),
    #     ("human", "用户消息：{message}")
    # ])
    #
    # parser = LenientAnalysisParser()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个客服系统的分析专家。分析用户消息，判断：
        1. 情绪：neutral(中性)/happy(开心)/angry(愤怒)/frustrated(沮丧)/sad(悲伤)
        2. 意图：presale(售前咨询)/aftersale(售后问题)/complaint(投诉)
        3. 情绪分数：-1(非常负面)到1(非常正面)

        注意：愤怒或极度沮丧的用户需要立即转人工服务。"""),
        ("human", "用户消息：{message}")
    ])

    parser = PydanticOutputParser(pydantic_object=AnalysisResult)

    chain = prompt | llm | parser

    try:
        result = await chain.ainvoke({"message": state["user_message"]})

        # 更新状态
        state["emotion"] = result.emotion
        state["intent"] = result.intent
        state["sentiment_score"] = result.sentiment_score

        print('emotion *******', result.emotion)
        # 修改：只标记需要高级客服，但不立即转人工
        # 让意图节点有机会处理，如果处理失败再转人工
        # 情绪驱动的路由决策
        if result.emotion in [Emotion.ANGRY, Emotion.FRUSTRATED]:
            state["need_senior_agent"] = True  # 标记需要高级客服
            state["need_human"] = False  # 不立即转人工，给AI一次机会
            state["routing_reason"] = f"检测到{result.emotion.value}情绪，将优先尝试AI安抚"
        elif result.sentiment_score < -0.5:
            state["need_human"] = True
            state["routing_reason"] = f"情绪分数过低({result.sentiment_score})，转人工处理"
        else:
            state["need_human"] = False
            state["need_senior_agent"] = False

        state["current_node"] = "analyze"

    except Exception as e:
        # state["error_count"] += 1
        # state["response"] = "系统分析出现错误，请稍后重试或转人工服务。"
        # state["need_human"] = True

        print(f"❌ LLM分析失败: {e}")
        # 降级处理：使用规则判断
        state = fallback_analysis(state)
        print(f"analyze_node error, {e}")

    return state


# ============ 节点2: 售前咨询节点 ============
async def presale_node(state: CustomerState) -> CustomerState:
    """处理售前咨询：产品介绍、价格、促销等"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是售前客服专家。你的职责：
            1. 热情介绍产品特点和优势
            2. 回答价格、促销活动相关问题
            3. 提供购买建议和对比分析
            4. 引导用户完成购买流程

            回复要求：积极、专业、有说服力"""),
        ("human", "用户问题：{message}\n用户情绪：{emotion}")
    ])

    chain = prompt | llm

    response = await chain.ainvoke({
        "message": state["user_message"],
        "emotion": state["emotion"].value if state["emotion"] else "unknown"
    })

    state["response"] = response.content
    state["action_taken"] = f"售前咨询处理 - 情绪:{state['emotion']}"
    state["current_node"] = "presale"

    return state

# ============ 节点3: 售后问题节点 ============
async def aftersale_node(state: CustomerState) -> CustomerState:
    """处理售后问题：退换货、维修、物流查询等"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是售后客服专家。你的职责：
            1. 耐心倾听用户问题
            2. 提供退换货政策说明
            3. 指导用户完成售后流程
            4. 查询订单和物流信息

            如果用户情绪负面，先表示理解和歉意。
            对于复杂问题，主动建议转人工处理。"""),
        ("human", "用户问题：{message}\n用户情绪：{emotion}\n情绪分数：{score}")
    ])

    chain = prompt | llm

    # 如果情绪很差，添加特殊处理提示
    extra_context = ""
    print('state.get("sentiment_score", 0 )-----', state.get("sentiment_score", 0 ))
    if state.get("sentiment_score", 0 ) < -0.3:
        extra_context = "\n注意：用户情绪较差，请先安抚情绪再解决问题。"

    response = await chain.ainvoke({
        "message": state["user_message"],
        "emotion": state["emotion"].value if state['emotion'] else "unknown",
        "score": state.get('sentiment_score', 0),
    })

    state['response'] = response.content + extra_context
    state['action_taken'] = f"售后处理 - 情绪分数： {state.get('sentiment_score')}"
    state['current_node'] = 'aftersale'
    return state

# ============ 节点4: 投诉处理节点 ============
async def complaint_node(state: CustomerState) -> CustomerState:
    """处理投诉：优先安抚，必要时转高级客服"""

    # 根据情绪强度决定处理方式
    if state.get('need_senior_agent', False) or state.get('retry_count', 0) >= 2:
        state['response'] = (
            "非常抱歉给您带来了不愉快的体验！您的投诉非常重要，"
            "我已为您转接高级客服经理，请稍等片刻，我们会立即处理您的问题。\n"
            f"【转接原因】：{state.get('routing_reason', '需要高级客服介入')}"
        )
        state['action_taken'] = "投诉转高级客服"
        state['need_human'] = True
        state['current_node'] = 'complaint'
        return state

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是投诉处理专家。处理原则：
            1. 首先诚恳道歉，表示理解
            2. 记录投诉要点
            3. 提供解决方案或补偿方案
            4. 如果用户情绪仍然很差，主动建议转人工

            语气：诚恳、专业、有同理心"""),
        ("human", "投诉内容：{message}\n用户情绪：{emotion}\n情绪分数：{score}")
    ])

    chain = prompt | llm

    response = await chain.ainvoke({
        "message": state["user_message"],
        "emotion": state["emotion"].value if state['emotion'] else "unknown",
        "score": state.get('sentiment_score', 0),
    })

    # 检查AI的回复是否有效安抚了用户
    # 这里简化处理：如果情绪分数很低且需要高级客服，建议转人工
    if state.get('need_senior_agent', False) and state.get('sentiment_score', 0) < 0.3:
        state['response'] = response.content + "\n\n如果以上方案仍不能解决您的问题，我可以为您转接高级客服经理。"
        state['retry_count'] = state.get('retry_count', 0) +1
    else:
        state['response'] = response.content

    state['action_taken'] = f"投诉处理 - {state['emotion']}"
    state['current_node'] = 'complaint'

    return state

# ============ 节点5: 人工/高级客服转接节点 ============
async def human_agent_node(state: CustomerState) -> CustomerState:
    """转接到人工客服"""

    if state.get('need_senior_agent', False):
        state['response'] = (
            f"【高级客服转接】\n"
            f"问题类型：{state.get('intent', 'unknown')}\n"
            f"用户情绪：{state.get('emotion', 'unknown')}\n"
            f"转接原因：{state.get('routing_reason', '情绪异常')}\n\n"
            f"正在为您转接高级客服，请保持在线，工号8888的客服经理将为您服务。"
        )
        state['action_taken'] = "转接高级人工客服"

    else:
        state['response'] = (
            f"正在为您转接人工客服，请稍候...\n"
            f"问题摘要：{state['user_message'][:100]}"
        )

        state['action_taken'] = "转接普通人工客服"

    state['current_node'] = 'human_agent'
    state['need_human'] = True
    return state
