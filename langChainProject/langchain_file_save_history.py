import json
import os
from typing import List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.chat_history import BaseChatMessageHistory

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv(verbose=True)
os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")


# ============ 1. 文件持久化历史记录类 ============
class FileChatHistory(BaseChatMessageHistory):
    """文件持久化的聊天历史"""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._messages: List[BaseMessage] = []
        self.load()

    @property
    def messages(self):
        return self._messages

    def add_message(self, message: BaseMessage):
        self._messages.append(message)
        self.save()

    def add_user_message(self, content: str):
        self.add_message(HumanMessage(content=content))

    def add_ai_message(self, content: str):
        self.add_message(AIMessage(content=content))

    def clear(self):
        self._messages.clear()
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        with open(self.filepath, 'w', encoding='utf-8') as f:
            data = [{"type": msg.type, "content": msg.content} for msg in self._messages]
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self):
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    if item["type"] == "human":
                        self._messages.append(HumanMessage(content=item["content"]))
                    else:
                        self._messages.append(AIMessage(content=item["content"]))
        except FileNotFoundError:
            pass

    def get_history_string(self):
        """将历史消息转换为字符串格式"""
        if not self._messages:
            return "暂无历史对话"

        history_text = []
        for msg in self._messages:
            if msg.type == "human":
                history_text.append(f"用户: {msg.content}")
            else:
                history_text.append(f"助手: {msg.content}")
        return "\n".join(history_text)


# ============ 2. 会话管理 ============
store = {}


def get_session_history(session_id: str):
    if session_id not in store:
        filepath = f"./chat_histories/{session_id}.json"
        store[session_id] = FileChatHistory(filepath)
    return store[session_id]


# ============ 3. 准备文档和向量库 ============
raw_docs = [
    "公司年假政策：工作满1年享10天，满3年享15天。",
    "远程办公政策：技术部门允许每周2天远程。",
    "加班费标准：工作日1.5倍，周末2倍，节假日3倍。"
]


def convert_to_documents(text_list: list[str]) -> list[Document]:
    return [Document(page_content=text) for text in text_list]


docs = convert_to_documents(raw_docs)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

documents = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={
        'normalize_embeddings': True,
        'batch_size': 32
    }
)

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db2"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)


# ============ 4. RAG链构建 ============
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def prepare_inputs(inputs):
    """准备prompt所需的输入字典"""
    # 1. 检索相关文档
    docs = retriever.invoke(inputs["question"])
    context = format_docs(docs)

    # 2. 处理历史消息
    chat_history_obj = inputs.get("chat_history")
    if chat_history_obj and hasattr(chat_history_obj, 'get_history_string'):
        chat_history_str = chat_history_obj.get_history_string()
    else:
        chat_history_str = "暂无历史对话"

    return {
        "context": context,
        "question": inputs["question"],
        "chat_history": chat_history_str,
    }


llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
你是一个企业政策问答助手。

规则：
1. 只能使用【上下文】和【历史对话】来回答问题
2. 不要编造
3. 如果不知道答案，就说不知道

【上下文】
{context}

【历史对话】
{chat_history}

"""),
    ("human", "{question}")
])

base_rag_chain = (
        RunnableLambda(prepare_inputs)
        | prompt
        | llm
        | StrOutputParser()
)

# ============ 5. 添加历史管理 ============
rag_chain_with_history = RunnableWithMessageHistory(
    base_rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)

# ============ 6. 测试运行 ============
if __name__ == "__main__":
    config = {"configurable": {"session_id": "user_001"}}

    print("=" * 50)
    print("第一轮对话")
    print("=" * 50)
    result1 = rag_chain_with_history.invoke(
        {"question": "公司年假是多少天？"},
        config=config
    )
    print(f"回答: {result1}")

    print("\n" + "=" * 50)
    print("第二轮对话（测试上下文记忆）")
    print("=" * 50)
    result2 = rag_chain_with_history.invoke(
        {"question": "那我工作两年呢？"},
        config=config
    )
    print(f"回答: {result2}")

    print("\n" + "=" * 50)
    print("查看保存的历史记录")
    print("=" * 50)
    # 读取保存的JSON文件验证
    with open("./chat_histories/user_001.json", 'r', encoding='utf-8') as f:
        history_data = json.load(f)
        for msg in history_data:
            print(f"{msg['type']}: {msg['content']}")