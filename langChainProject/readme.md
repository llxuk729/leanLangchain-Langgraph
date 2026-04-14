```
创建项目文件夹并初始化：
mkdir langchain-deepseek-study
cd langchain-deepseek-study
uv init  # 生成 pyproject.toml
uv venv  # 创建虚拟环境 (.venv)

添加核心依赖（uv 会自动解析并安装）：
uv add langchain langchain-core langchain-deepseek python-dotenv

创建 .env 文件：
touch .env
# 在 .env 中填入：
DEEPSEEK_API_KEY=sk-你的DeepSeek密钥
LANGSMITH_API_KEY=你的LangSmith密钥 (可选，建议注册一个免费账号)
LANGSMITH_TRACING=true
```