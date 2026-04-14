import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 禁用 tokenizer 并行

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import  Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv(verbose=True)
os.environ['OPENAI_API_KEY'] = os.getenv("DEEPSEEK_API_KEY")
from langchain_core.documents import Document

# 1. 示例文档
raw_docs = [
    "公司年假政策：工作满1年享10天，满3年享15天。",
    "远程办公政策：技术部门允许每周2天远程。",
    "加班费标准：工作日1.5倍，周末2倍，节假日3倍。"
]

def convert_to_documents(text_list: list[str]) -> list[Document]:
    """
    将字符串列表转换为langchain Document对象列表
    """
    return [Document(page_content=text) for text in text_list]

docs = convert_to_documents(raw_docs)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

documents = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
model_name="BAAI/bge-large-zh-v1.5",
    model_kwargs={'device': 'cpu'},  # 如果有 GPU，改为 'cuda'
    encode_kwargs={
        'normalize_embeddings': True,  # BGE 模型推荐归一化
        'batch_size': 32  # 批量处理大小
    }
)

# retriever
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db2"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

from langchain_core.prompts import ChatPromptTemplate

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

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="deepseek-chat",
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    temperature=0
)

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from functools import  lru_cache
@lru_cache(maxsize=100)
def cached_retrieve(question: str):
    """缓存检索结果，提高性能"""
    return_docs = retriever.invoke(question)
    return format_docs(return_docs)

def prepare_inputs(inputs):
    """准备prompt所需的输入字典"""
    # 先执行检索
    retrieved_docs = cached_retrieve(inputs["question"])
    context = format_docs(retrieved_docs)
    return {
        "context": context,
        "question": inputs["question"],
        "chat_history": inputs.get("chat_history", []),
    }

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

from operator import itemgetter

base_rag_chain  = (
    # RunnableLambda(prepare_inputs)
    RunnableLambda(lambda inputs: {
        "context": format_docs(retriever.invoke(inputs["question"])),
        "question": inputs["question"],
        "chat_history": inputs.get("chat_history", []),
    })
    | prompt
    | llm
    | StrOutputParser()
)

# 多轮对话
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

rag_chain_with_history = RunnableWithMessageHistory(
    base_rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)

config = {"configurable": {"session_id": "user_001"}}

# print(
#     rag_chain_with_history.invoke({"question": "公司年假是多少天？"}, config=config)
# )

# print("-" * 50)

# print(
#     rag_chain_with_history.invoke({
#         "question": "那我工作两年呢？"
#     }, config=config)
# )


if __name__ == "__main__":
    try:
        # print(
        #     rag_chain_with_history.invoke({"question": "公司年假是多少天？"}, config=config)
        # )

        # 流式输出答案
        for chunk in rag_chain_with_history.stream(
                {"question": "公司年假是多少天？"},
                config=config
        ):
            print(chunk, end="", flush=True)

        print("-" * 50)

        print(
            rag_chain_with_history.invoke({
                "question": "那我工作两年呢？"
            }, config=config)
        )
    finally:
        import gc
        gc.collect()