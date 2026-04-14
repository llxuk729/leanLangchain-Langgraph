import  asyncio
import  uuid
from datetime import datetime
from customer_service_bot_advance.state import create_initial_state
from customer_service_bot_advance.graph import create_customer_service_graph


class CustomerServiceBot:
    def __init__(self):
        self.app = create_customer_service_graph()
        self.conversation_threads = {}
        self.conversation_memory = {}

    async def process_message(self, user_id: str, message: str):
        """"""

        thread_id = self.conversation_threads.get(user_id)
        if not thread_id:
            thread_id = str(uuid.uuid4())
            self.conversation_threads[user_id] = thread_id
            self.conversation_memory[user_id] = []

        self.conversation_memory[user_id].append({
            "role": "user",
            "content": message,
            "timestamp": datetime.now().isoformat()
        })

        initial_state = create_initial_state(user_id, message)
        initial_state['conversation_history'] = self.conversation_memory[user_id]

        config = {"configurable": {"thread_id": thread_id}}

        print("=" * 60 )
        # print(f"👤 用户[{user_id}] 第{len(self.conversation_memory[user_id])}轮: {message}")

        final_state = await self.app.ainvoke(initial_state, config = config)

        if final_state.get('response'):
            self.conversation_memory[user_id].append({
                "role": "assistant",
                "content": final_state['response'],
                "timestamp": datetime.now().isoformat()
            })

        # 输出详细信息
        print(f"\n📊 分析结果:")
        print(f"  情绪: {final_state.get('emotion')} (分数:{final_state.get('sentiment_score')})")
        print(f"  意图: {final_state.get('intent')}")
        print(f"  当前轮数: {final_state.get('conversation_turn')}/{final_state.get('max_ai_turns')}")

        print(f"\n💬 AI响应:")
        print(final_state.get('response', '')[:500])

        if final_state.get('need_human'):
            print(f"\n👨‍💼 [转人工] {final_state.get('action_taken')}")
        elif final_state.get('need_ticket'):
            print(f"\n📋 [引导工单] {final_state.get('action_taken')}")
        else:
            print(f"\n🔄 [操作] {final_state.get('action_taken')}")

        return final_state


async def demo_presale():
    """演示售前流程（3轮转人工）"""
    bot = CustomerServiceBot()
    user_id = "presale_user"

    messages = [
        "你好，我想了解一下你们的产品",
        "主要有什么功能？和竞品比有什么优势？",
        "价格是多少？现在有优惠吗？",
        "好的，我考虑一下"  # 第4轮，应该已经触发转人工
    ]

    print("\n" + "🎯" * 30)
    print("售前场景演示：3轮AI对话后转人工销售")
    print("🎯" * 30)

    for msg in messages:
        await bot.process_message(user_id, msg)
        await asyncio.sleep(1)


async def demo_aftersale():
    """演示售后流程（5轮后引导工单）"""
    bot = CustomerServiceBot()
    user_id = "aftersale_user"

    messages = [
        "我买的商品好像有问题",
        "屏幕有坏点，能换货吗？",
        "订单号是ORD-2024-001234",
        "我在外地，怎么寄回？",
        "换货需要多久？",
        "能不能快点处理？"  # 第6轮，应该引导工单
    ]

    print("\n" + "📦" * 30)
    print("售后场景演示：5轮AI对话后引导提交工单")
    print("📦" * 30)

    for msg in messages:
        await bot.process_message(user_id, msg)
        await asyncio.sleep(1)


async def demo_complaint():
    """演示投诉流程（快速转高级客服）"""
    bot = CustomerServiceBot()
    user_id = "complaint_user"

    messages = [
        "你们服务太差了！我要投诉！",
        "等了3天都没人回复，气死我了！"
    ]

    print("\n" + "⚠️" * 30)
    print("投诉场景演示：2轮AI安抚后转高级客服")
    print("⚠️" * 30)

    for msg in messages:
        await bot.process_message(user_id, msg)
        await asyncio.sleep(1)


async def main():
    """运行所有演示"""
    # await demo_presale()
    print("\n" + "=" * 60 + "\n")
    await demo_aftersale()
    # print("\n" + "=" * 60 + "\n")
    # await demo_complaint()


if __name__ == "__main__":
    asyncio.run(main())