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
from pydantic import BaseModel,Field, ConfigDict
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
    # pydantic配置序列化行为, 自动使用枚举的值
    model_config = ConfigDict(use_enum_values=True)  # 关键配置

    emotion: Emotion = Field(description="用户情绪")
    intent: Intent = Field(description="用户意图")
    sentiment_score: float = Field(description="情绪分数，范围-1到1")
    confidence: Optional[float] = Field(default=0.8, description="分析置信度，默认0.8")


# ============ 宽松解析器 ============
class LenientAnalysisParser(BaseOutputParser[AnalysisResult]):
    def parse(self, text: str) -> AnalysisResult:
        try:
            text = text.strip()
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group()
            data = json.loads(text)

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
            print(f"解析失败: {e}")
            return AnalysisResult(
                emotion=Emotion.NEUTRAL,
                intent=Intent.AFTERSALE,
                sentiment_score=0.0,
                confidence=0.5
            )


# ============ 降级分析 ============
def fallback_analysis(state: CustomerState) -> CustomerState:
    message_lower = state["user_message"].lower()

    # 情绪判断
    angry_keywords = ["生气", "愤怒", "垃圾", "差劲", "投诉", "气死", "失望"]
    if any(kw in message_lower for kw in angry_keywords):
        state["emotion"] = Emotion.ANGRY
        state["sentiment_score"] = -0.8
        state["need_senior_agent"] = True
    else:
        state["emotion"] = Emotion.NEUTRAL
        state["sentiment_score"] = 0.0
        state["need_senior_agent"] = False

    # 意图判断
    if any(kw in message_lower for kw in ["买", "价格", "功能", "介绍", "多少钱"]):
        state["intent"] = Intent.PRESALE
        state["max_ai_turns"] = 3  # 售前最多3轮
    elif any(kw in message_lower for kw in ["退货", "换货", "维修", "物流"]):
        state["intent"] = Intent.AFTERSALE
        state["max_ai_turns"] = 5  # 售后最多5轮
    elif any(kw in message_lower for kw in ["投诉", "差评", "不满"]):
        state["intent"] = Intent.COMPLAINT
    else:
        state["intent"] = Intent.AFTERSALE
        state["max_ai_turns"] = 5

    state["need_human"] = False
    state["current_node"] = "analyze"

    return state


# ============ 节点1: 情绪和意图分析节点 ============
async def analyze_node(state: CustomerState) -> CustomerState:
    """分析用户消息的情绪和意图"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个客服系统的分析专家。分析用户消息，返回JSON格式结果。

        必须包含字段：
        - emotion: neutral(中性)/happy(开心)/angry(愤怒)/frustrated(沮丧)/sad(悲伤)
        - intent: presale(售前咨询)/aftersale(售后问题)/complaint(投诉)
        - sentiment_score: -1到1的数字，-1最负面，1最正面
        - confidence: 0到1的数字，表示置信度

        示例输出：{{"emotion": "neutral", "intent": "presale", "sentiment_score": 0.5, "confidence": 0.9}}
        注意：只返回JSON，不要有其他内容
        """),
        ("human", "用户消息：{message}")
    ])

    parser = LenientAnalysisParser()

    # prompt = ChatPromptTemplate.from_messages([
    #     ("system", """你是一个客服系统的分析专家。分析用户消息，判断：
    #     1. 情绪：neutral(中性)/happy(开心)/angry(愤怒)/frustrated(沮丧)/sad(悲伤)
    #     2. 意图：presale(售前咨询)/aftersale(售后问题)/complaint(投诉)
    #     3. 情绪分数：-1(非常负面)到1(非常正面)
    #
    #     注意：愤怒或极度沮丧的用户需要立即转人工服务。"""),
    #     ("human", "用户消息：{message}")
    # ])

    parser = PydanticOutputParser(pydantic_object=AnalysisResult)

    chain = prompt | llm | parser

    try:
        result = await chain.ainvoke({"message": state["user_message"]})

        # 更新状态
        state["emotion"] = result.emotion
        state["intent"] = result.intent
        state["sentiment_score"] = result.sentiment_score

        # 根据意图设置最大AI对话轮数
        if result.intent == Intent.PRESALE:
            state["max_ai_turns"] = 3 # 售前： 3轮后转人工
        elif result.intent == Intent.AFTERSALE:
            state["max_ai_turns"] = 5 # 售后： 5轮后引导提工单
        else: # 投诉
            state["max_ai_turns"] = 2 # 投诉： 2轮后转高级客服

        print(f"✅ 分析: {result.intent}, 情绪:{result.emotion}, 分数:{result.sentiment_score}")

        print('emotion *******', result.emotion)
        # 修改：只标记需要高级客服，但不立即转人工
        # 让意图节点有机会处理，如果处理失败再转人工
        # 情绪驱动的路由决策
        if result.emotion in [Emotion.ANGRY, Emotion.FRUSTRATED]:
            state["need_senior_agent"] = True  # 标记需要高级客服
            # state["need_human"] = False  # 不立即转人工，给AI一次机会
            state["routing_reason"] = f"检测到{result.emotion}情绪，将优先尝试AI安抚"
        # elif result.sentiment_score < -0.5:
        #     state["need_human"] = True
        #     state["routing_reason"] = f"情绪分数过低({result.sentiment_score})，转人工处理"
        # else:
        #     state["need_human"] = False
        #     state["need_senior_agent"] = False

        state["current_node"] = "analyze"

    except Exception as e:
        # state["error_count"] += 1
        # state["response"] = "系统分析出现错误，请稍后重试或转人工服务。"
        # state["need_human"] = True

        print(f"❌ LLM分析失败: {e}")
        # 降级处理：使用规则判断
        state = fallback_analysis(state)
        print(f"analyze_node error, {e}")

    del state["conversation_turn"] # 不触发累加
    return state


# ============ 节点2: 售前咨询节点（积极促成转化） ============
async def presale_node(state: CustomerState) -> CustomerState:
    """处理售前咨询：产品介绍、价格、促销等,积极回应，3轮后主动转人工"""

    # 检查是否达到转人工阈值
    if state["conversation_turn"] >= state["max_ai_turns"]:
        state['need_human'] = True
        state['response'] = f"""
            非常感谢您对我们产品的关注！我们已经进行了{state['conversation_turn']}轮详细沟通。
    
            为了更好地帮您选择合适的产品并享受专属优惠，我为您转接专业的销售顾问。
            
            【转接信息】
            - 销售顾问：王经理
            - 工号：8001
            - 预计等待：< 30秒
            
            或者您可以留下联系方式，我们会立即联系您！
        """

        # 转人工时不再增加轮数
        state['action_taken'] = f"售前{state['conversation_turn']}轮后转人工"
        state["current_node"] = "presale"
        return state

    # 售前AI对话（积极、热情、有转化导向）
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是售前客服专家,目标：促成销售。你的职责：
            1. **热情主动**：用积极语气，多用感叹号和表情
            2. **挖掘需求**：主动询问使用场景、预算
            3. **突出卖点**：强调产品优势和促销活动
            4. **制造紧迫感**：提及限时优惠、库存紧张
            5. **引导行动**：主动建议留资、预约演示
            
            【重要】如果这是第3轮对话，要在回复末尾主动提出转人工。
            
            回复格式：先回答问题，然后加一句引导语。
            回复要求：积极、专业、有说服力"""),
        ("human", """【对话历史】
            {history}
            
            【当前轮数】第{turn}轮（最多{max_turns}轮）
            【用户问题】{message}
            【用户情绪】{emotion}
            
            请回复：""")
    ])

    # 构建对话历史
    history_text = "\n".join([f"{h['role']}: {h['content']}" for h in state['conversation_history']
                              [-3:]]
                             )

    chain = prompt | llm

    response = await chain.ainvoke({
        "history": history_text or '无历史记录',
        "turn": state["conversation_turn"],
        "max_turns": state["max_ai_turns"],
        "message": state["user_message"],
        "emotion": state["emotion"] if state["emotion"] else "unknown"
    })

    # 如果是第2轮，主动添加转人工预告
    if state['conversation_turn'] == state['max_ai_turns'] - 1:
        response.content += "\n\n💡 温馨提示：下一轮我将为您转接专业的销售顾问，给您更详细的产品讲解和专属优惠！"



    state["response"] = response.content
    state["action_taken"] = f"售前咨询处理 - 情绪:{state['emotion']}, 售前第{state['conversation_turn']}轮回复"
    state["current_node"] = "presale"

    # 增加对话轮数
    state['conversation_turn'] = 1
    return state

# ============ 节点3: 售后问题节点（引导提工单） ============
async def aftersale_node(state: CustomerState) -> CustomerState:
    """处理售后问题：退换货、维修、物流查询等"""

    # 检查是否需要引导提工单
    if state["conversation_turn"] >= state["max_ai_turns"]:
        state["need_ticket"] = True
        state["response"] = f"""
            感谢您的耐心沟通！为了更高效地解决您的售后问题，建议您提交工单，我们的技术团队会优先处理。
        
            📋 **提交工单方式**：
            
            1. **在线提交通道**：
               🔗 https://support.example.com/ticket/new
               
            2. **扫码提交通单**：
               [二维码图片]
               
            3. **工单填写指南**：
               - 选择问题类型（退货/换货/维修/物流）
               - 上传订单号和问题截图
               - 描述详细情况
               
            ⚡ **处理时效**：
            - 普通工单：2小时内响应
            - 紧急工单（选择"加急"）：30分钟内响应
            
            💡 **温馨提示**：提交工单后，您可以在 https://support.example.com/ticket/status 查询处理进度
            
            是否需要我帮您预填工单信息？
        """
        state["action_taken"] = f"售后{state['conversation_turn']}轮后引导提工单"
        state["current_node"] = "aftersale"
        state['conversation_turn'] = 1
        return state

    # 售后AI对话（耐心、标准化）
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是售后客服专家, 目标：高效解决售后问题。原则：
                   1. **标准化流程**：先确认订单号→了解问题→提供解决方案
                2. **收集信息**：主动询问订单号、产品型号、问题描述
                3. **提供方案**：退换货流程、维修指引、物流查询
                4. **预社工单**：如果第4-5轮还未解决，主动介绍工单系统
                
                【重要】第5轮必须引导用户提交工单。
                
                保持耐心和专业，适当表达歉意。"""),
                ("human", """【对话历史】
        {history}
        
        【当前轮数】第{turn}轮（最多{max_turns}轮后提工单）
        【用户问题】{message}
        【用户情绪】{emotion}
        
        请回复：""")
    ])

    history_text = "\n".join([f"{h['role']}: {h['content']}" for h in state["conversation_history"][-5:]])

    chain = prompt | llm

    response = await chain.ainvoke({
        "history": history_text or "无历史记录",
        "turn": state["conversation_turn"],
        "max_turns": state["max_ai_turns"],
        "message": state["user_message"],
        "emotion": state["emotion"] if state['emotion'] else "unknown",
        "score": state.get('sentiment_score', 0),
    })

    # 第4轮时预告工单
    if state["conversation_turn"] == state["max_ai_turns"] - 1:
        response.content += "\n\n📌 温馨提示：如果问题仍未解决，下一轮我会引导您提交工单，我们的技术团队会优先处理。"

    state['response'] = response.content
    state['action_taken'] = f"售后处理 - 情绪分数： {state.get('sentiment_score')},售后第{state['conversation_turn'] + 1}轮回复"
    state['current_node'] = 'aftersale'

    # 增加1轮，LangGraph 自动累加
    state['conversation_turn'] = 1

    print(f"aftersale_node #######, {state['conversation_turn']}")

    return state

# ============ 节点4: 投诉处理节点 ============
async def complaint_node(state: CustomerState) -> CustomerState:
    """处理投诉：优先安抚，必要时转高级客服"""

    if state.get("need_senior_agent", False) or state["conversation_turn"] >= 2:
        state["need_human"] = True
        state["response"] = """
    非常抱歉给您带来不愉快的体验！我已将您的问题升级处理。

    👨‍💼 **高级客服经理接入中...**

    【处理承诺】
    - 响应时间：< 1分钟
    - 解决方案：24小时内给出
    - 补偿方案：根据具体情况确定

    📞 紧急情况可拨打客服热线：400-888-8888

    请稍等，高级客服经理即将为您服务...
    """
        state["action_taken"] = "投诉转高级客服"
        state["current_node"] = "complaint"
        return state

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是投诉处理专家。策略：

        1. **诚恳道歉**：先表达歉意和理解
        2. **记录问题**：确认投诉要点
        3. **提供补偿**：优惠券、积分、小礼品
        4. **升级渠道**：如果用户仍不满，转高级客服
        
        语气：诚恳、专业、有同理心"""),
        ("human", """投诉内容：{message}
用户情绪：{emotion}
情绪分数：{score}

请回复：""")
    ])

    chain = prompt | llm

    response = await chain.ainvoke({
        "message": state["user_message"],
        "emotion": state["emotion"] if state['emotion'] else "unknown",
        "score": state.get('sentiment_score', 0),
    })


    state['response'] = response.content

    state['action_taken'] = f"投诉处理 - {state['emotion']}, 投诉处理第{state['conversation_turn']}轮"
    state['current_node'] = 'complaint'

    state['conversation_turn'] = 1

    return state

# ============ 节点5: 人工/高级客服转接节点 ============
async def human_agent_node(state: CustomerState) -> CustomerState:
    """转接人工客服"""

    if state.get("need_senior_agent", False):
        state["response"] = f"""
【高级客服转接中...】

📋 **工单信息**：
- 用户ID：{state['user_id']}
- 问题类型：{state.get('intent', 'unknown')}
- 情绪状态：{state.get('emotion', 'unknown')}
- 对话轮数：{state.get('conversation_turn', 0)}轮
- 转接原因：{state.get('routing_reason', '需要人工介入')}

👨‍💼 **高级客服经理**（工号：8888）正在接入...

预计等待时间：< 30秒

或者您可以：
1. 留下联系方式，我们主动联系您
2. 拨打紧急热线：400-888-8888

请稍候...
"""
    else:
        # 售前转人工的特殊处理
        if state.get("intent") == Intent.PRESALE:
            state["response"] = f"""
🎉 **转接销售顾问中...**

【销售专属通道】
- 顾问：张销售（金牌顾问）
- 工号：8001
- 特长：产品深度讲解、专属优惠

💝 **专属福利**：
- 新客立减50元优惠券
- 免息分期资格
- 延保服务5折

点击链接立即对话：https://chat.example.com/sales/{state['user_id']}

或等待系统自动转接（预计10秒）...
"""
        else:
            state["response"] = f"""
正在为您转接人工客服...

当前排队位置：第1位
预计等待时间：< 1分钟

【工单已自动创建】
工单号：TK{hash(state['user_id']) % 1000000:06d}
查询链接：https://support.example.com/ticket

为加快处理，请准备好：
1. 订单号
2. 问题截图
3. 联系方式

感谢您的耐心等待！
"""

    state["action_taken"] = "转人工客服"
    state["current_node"] = "human_agent"
    state["need_human"] = True

    return state