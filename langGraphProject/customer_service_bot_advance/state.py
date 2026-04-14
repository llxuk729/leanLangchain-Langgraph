from typing import TypedDict, Optional, Literal, List, Annotated
from operator import add
from enum import Enum


class Emotion(str, Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    ANGRY = "angry"
    FRUSTRATED = "frustrated"
    SAD = "sad"


class Intent(str, Enum):
    PRESALE = "presale"  # 售前咨询
    AFTERSALE = "aftersale"  # 售后问题
    COMPLAINT = "complaint"  # 投诉


class CustomerState(TypedDict):
    """客户服务状态"""
    # 输入
    user_id: str
    user_message: str
    conversation_history: Annotated[List[dict], add]

    # LLM分析结果
    emotion: Optional[Emotion]
    intent: Optional[Intent]
    sentiment_score: Optional[float]  # -1到1，负值表示负面情绪

    # 对话计数
    conversation_turn: Annotated[int, add] # 当前对话轮数
    max_ai_turns: int # 最大AI处理轮数

    # 路由决策
    need_human: bool
    need_senior_agent: bool
    need_ticket: bool # 是否需要提工单
    routing_reason: Optional[str]
    retry_count: Optional[int]   # 新增：安抚重试次数

    # 输出
    response: Optional[str]
    action_taken: Optional[str]

    # 元数据
    current_node: str
    error_count: int


def create_initial_state(user_id: str, message: str) -> CustomerState:
    """创建初始状态"""
    return CustomerState(
        user_id=user_id,
        user_message=message,
        conversation_history=[],
        emotion=None,
        intent=None,
        sentiment_score=None,
        conversation_turn=0,  # 初始为1
        max_ai_turns=3,  # 售前默认3轮，售后会覆盖
        need_human=False,
        need_senior_agent=False,
        routing_reason=None,
        retry_count=0,
        response=None,
        action_taken=None,
        current_node="analyze",
        error_count=0
    )