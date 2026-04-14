### ️ LangChain Tool Calling 学习计划

#### 学习目标

掌握 LangChain 中 Tool Calling 的核心机制，能够构建能够调用外部工具、API 和函数的智能代理（Agent）。

#### 学习前提

- **Python 基础**：熟悉 Python 编程，特别是函数定义、装饰器和异步编程（`asyncio`）基础。
- **LLM 基础**：了解大语言模型（LLM）的基本概念，如提示词（Prompt）、上下文（Context）等。
- **环境准备**：安装 Python 3.8+，并准备好 OpenAI 或其他兼容 LangChain 的 LLM API 密钥。

---

#### 第一周：LangChain 基础与 Tool Calling 入门

**目标**：搭建开发环境，理解 LangChain 核心概念，并成功实现第一个 Tool Calling。

1. **环境搭建与核心概念回顾 (1-2 天)**
    - **安装**：`pip install langchain langchain-openai python-dotenv`
    - **核心组件**：快速回顾 LLM、ChatModel、PromptTemplate 和 LCEL (LangChain Expression Language) 的基本用法。
    - **动手实践**：使用 `ChatOpenAI` 或 `ChatAnthropic` 模型，通过 LCEL 构建一个简单的问答链（Chain）。
2. **初识 Tool Calling (2-3 天)**
    - **概念理解**：理解 Tool Calling 的本质是让 LLM 以结构化的方式（通常是 JSON）输出它想要调用的函数名和参数。
    - **LangChain 的 **`@tool`** 装饰器**：学习如何使用 `@tool` 装饰器将一个普通的 Python 函数转换为 LangChain 可以识别的工具。
    - **动手实践**：
        - 创建一个简单的工具，例如 `get_current_weather(location: str)` 或 `calculator(expression: str)`。
        - 使用 `create_tool_calling_agent` 或 `AgentExecutor` 将 LLM 与你的工具绑定。
        - 运行一个查询，例如“今天北京的天气怎么样？”，观察 LLM 如何决定调用你的工具并返回结果。
3. **理解 Agent 执行流程 (1-2 天)**
    - **AgentExecutor**：深入学习 `AgentExecutor` 的工作原理，它是如何接收用户输入、让 LLM 规划、调用工具、处理工具输出并生成最终响应的。
    - **动手实践**：在你的第一个 Agent 中加入日志或回调（Callbacks），观察每一步的执行过程。

#### 第二周：深入 Tool Calling 与多工具协同

**目标**：掌握更复杂的工具定义，并让 Agent 能够灵活地在多个工具间进行选择。

1. **构建更复杂的工具 (2-3 天)**
    - **工具参数**：学习如何定义带有多个参数、不同类型参数（如 `str`, `int`, `bool`, `list`）的工具。
    - **工具描述**：理解工具描述（description）的重要性，它是 LLM 决定是否使用该工具的关键。学习如何编写清晰、准确的描述。
    - **动手实践**：创建一个查询股票价格的工具 `get_stock_price(symbol: str)`，或者一个搜索新闻的工具 `search_news(query: str, num_results: int = 5)`。
2. **多工具协同 (2-3 天)**
    - **工具列表**：学习如何将多个工具传递给 `AgentExecutor`。
    - **Agent 决策**：观察并理解 LLM 如何根据用户查询的意图，从多个可用工具中选择最合适的一个或多个。
    - **动手实践**：结合之前的天气工具和股票工具，创建一个 Agent。尝试提问“对比一下北京和旧金山的天气，并告诉我苹果公司的股价”，观察 Agent 的行为。
3. **处理工具调用错误 (1-2 天)**
    - **错误处理**：学习如何在工具函数内部进行错误处理（例如，API 请求失败、参数无效等），并返回有意义的错误信息给 LLM。
    - **LLM 的自我修正**：观察当工具返回错误时，LLM 是否会尝试修正参数或采取其他行动。
    - **动手实践**：故意让你的股票查询工具返回一个错误（例如，查询一个不存在的股票代码），观察 Agent 的反应。

#### 第三周：高级 Tool Calling 与自定义 Agent

**目标**：探索高级 Tool Calling 技术，并学习如何自定义 Agent 的行为。

1. **使用内置工具 (2-3 天)**
    - **LangChain 社区工具**：探索 `langchain-community` 包中提供的丰富内置工具，如 `DuckDuckGoSearchRun`（网络搜索）、`WikipediaQueryRun`（维基百科查询）等。
    - **动手实践**：使用内置的搜索工具，构建一个可以回答实时信息问题的 Agent。
2. **自定义 Agent 逻辑 (2-3 天)**
    - **Agent 类型**：了解不同类型的 Agent（如 `ReAct`, `Plan-and-Execute`），虽然 `create_tool_calling_agent` 是最常用的，但了解其他类型有助于理解 Agent 的设计模式。
    - **自定义提示词**：学习如何通过自定义系统提示词来引导 Agent 的行为，例如，要求它以特定格式输出，或在调用工具前进行思考（Chain-of-Thought）。
    - **动手实践**：修改 Agent 的系统提示词，让它扮演一个“数据分析专家”，并为其提供数据查询和简单计算的工具。
3. **结构化输出与工具调用 (1-2 天)**
    - **结合 Output Parsers**：学习如何将 Tool Calling 与结构化输出解析器（如 `PydanticOutputParser`）结合，确保工具的输出也是结构化的，方便后续处理。
    - **动手实践**：创建一个工具，其输出是一个 Pydantic 模型，然后让 Agent 调用它，并最终将结果解析为 JSON 格式。

#### 第四周：项目实战与最佳实践

**目标**：通过一个完整的项目巩固所学知识，并了解生产环境中的最佳实践。

1. **项目实战：构建一个智能研究助手 (3-4 天)**
    - **项目描述**：构建一个 Agent，它可以接收一个研究主题，然后自动执行以下操作：
        - 使用搜索工具查找相关信息。
        - 使用网页加载工具读取关键网页内容。
        - 使用文本总结工具生成一份简要报告。
    - **技术栈**：LangChain, `DuckDuckGoSearchRun`, `WebBaseLoader`, `RecursiveCharacterTextSplitter`, LLM。
    - **动手实践**：从零开始设计、编码和测试你的研究助手。
2. **性能与成本优化 (1-2 天)**
    - **缓存**：了解如何使用 LangChain 的缓存机制（如 `InMemoryCache` 或 `RedisCache`）来避免重复的 LLM 调用和工具调用，从而节省成本和降低延迟。
    - **异步调用**：学习如何使用异步方式（`ainvoke`）来并行执行多个工具调用，提高 Agent 的响应速度。
3. **调试与监控 (1-2 天)**
    - **LangSmith**：了解 LangSmith（LangChain 的官方调试和监控平台），学习如何使用它来追踪 Agent 的执行轨迹、分析提示词和工具调用的性能。
    - **动手实践**：将你的研究助手项目连接到 LangSmith，观察并分析其运行日志。

#### 学习资源推荐

- **官方文档**：LangChain 的官方文档是最权威、最及时的学习资源。重点关注 `Agents`, `Tools`, 和 `Tool Calling` 相关章节。
- **GitHub 仓库**：浏览 LangChain 的官方 GitHub 仓库，查看示例代码和集成。
- **社区博客与教程**：关注 LangChain 官方博客和活跃的社区博主，获取最新的实践技巧。
