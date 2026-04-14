import asyncio
import uuid
from datetime import datetime
from customer_service_bot.state import create_initial_state
from customer_service_bot.graph import create_customer_service_graph


class CustomerServiceBot:
    def __init__(self):
        self.app = create_customer_service_graph()
        self.conversation_threads = {}

    async def process_message(self, user_id: str, message: str) -> dict:
        """处理用户消息"""

        # print('process_message', user_id, message)

        # 生成会话ID
        thread_id = self.conversation_threads.get(user_id)
        if not thread_id:
            thread_id = str(uuid.uuid4())
            self.conversation_threads[user_id] = thread_id

        # 创建初始状态
        initial_state = create_initial_state(user_id, message)

        # 配置（支持checkpoint）
        config = {"configurable": {"thread_id": thread_id}}

        # 运行图
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 用户[{user_id}]: {message}")

        final_state = await self.app.ainvoke(initial_state, config=config)

        # 输出处理结果
        print(f"🤖 情绪识别: {final_state.get('emotion')} (分数:{final_state.get('sentiment_score')})")
        print(f"🎯 意图识别: {final_state.get('intent')}")
        print(f"🔄 处理节点: {final_state.get('current_node')}")
        print(f"📝 响应: {final_state.get('response')[:200]}...")

        if final_state.get('need_human'):
            print(f"👨‍💼 已转人工: {final_state.get('action_taken')}")

        return final_state


async def demo():
    """演示智能客服路由系统"""

    bot = CustomerServiceBot()

    # 测试用例
    test_cases = [
        # 售前咨询
        ("user1", "你好，我想了解一下你们的产品有什么功能？价格是多少？"),

        # 售后问题
        ("user2", "我买的商品坏了，想申请退货，怎么操作？"),

        # 愤怒用户 - 应该触发高级客服
        ("user3", "你们的服务太差了！我等了3天都没有收到回复，我要投诉！气死我了！"),

        # 沮丧用户 - 转人工
        ("user4", "唉...这个问题我已经反馈了5次了，每次都让我等，到底能不能解决？"),

        # 投诉但情绪尚可
        ("user5", "我要投诉，你们的物流太慢了，不过希望你们能改进一下。"),

        # 开心用户
        ("user6", "收到产品了，质量很好，给你们点赞！还想再买一个。"),
    ]

    print("=" * 60)
    print("智能客服路由系统 v1.0 - 演示模式")
    print("=" * 60)
    print("特性：")
    print("  ✅ 情绪识别（愤怒/沮丧自动转高级客服）")
    print("  ✅ 意图分类（售前/售后/投诉）")
    print("  ✅ 动态路由")
    print("  ✅ 状态持久化")
    print("=" * 60)

    for user_id, message in test_cases:
        await bot.process_message(user_id, message)
        print("-" * 60)
        await asyncio.sleep(1)  # 模拟间隔


async def interactive_mode():
    """交互模式"""
    bot = CustomerServiceBot()
    user_id = input("请输入用户ID: ").strip() or "test_user"

    print(f"\n欢迎来到智能客服系统，用户 {user_id}")
    print("输入 'quit' 退出，输入 'status' 查看当前会话状态\n")

    while True:
        user_input = input("\n👤 你: ").strip()

        if user_input.lower() == 'quit':
            print("感谢使用，再见！")
            break
        elif user_input.lower() == 'status':
            print(f"当前会话ID: {bot.conversation_threads.get(user_id, '未开始')}")
            continue

        if not user_input:
            continue

        result = await bot.process_message(user_id, user_input)
        print(f"\n🤖 客服: {result.get('response')}")


if __name__ == "__main__":
    # 运行演示模式
    asyncio.run(demo())

    # 如需交互模式，取消下面注释
    # asyncio.run(interactive_mode())