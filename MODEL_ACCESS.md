> 当前源码已支持纯 API 上传与检索。页面需要分别配置聊天模型和“文档向量模型”。本轮不重新生成 EXE，旧 EXE 沿用此前功能。完整操作见 [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)。

# 多模型接入（第一阶段）

本次在现有 RAG 上增加模型适配层，保留文档解析、ChromaDB、BM25、RRF、Reranker和上下文扩展，同时增加独立的 Embedding API 适配。未配置时仍使用原来的 Ollama。已有 Agent 的模型调用也复用该适配层；合同审查提示词及 Agent 扩展留待下一阶段。


## 本机 Python 环境与启动

项目解释器为 `D:\RAG\.venv\Scripts\python.exe`（Python 3.12）。在 PyCharm / VS Code 中选择此解释器即可。环境复用本机已安装的 CPU 版 PyTorch，其余缺失依赖安装在项目 `.venv` 中。

在项目目录执行：

```powershell
.\rag.bat start
.\rag.bat status
.\rag.bat stop
.\rag.bat log
```

通过当前 `rag.bat` 启动时，知识库位于 `data\chroma_db`，API 向量空间按模型独立保存。聊天配置和向量配置分别位于 `config\model_config.json` 与 `config\embedding_config.json`。旧知识库保留，不自动迁移。

默认访问 `http://127.0.0.1:8001`。启动脚本自动使用项目解释器，后台运行，日志分别写入 `rag.log` 和 `rag.error.log`。使用 Ollama 向量模型时连接其服务；聊天和向量均使用 API 时，无需安装 Ollama。

安装依赖时若遇到 Windows 临时目录路径过长，可将当前终端的 `TEMP`、`TMP` 设置为项目内的短路径 `.tmp`。`requirements.txt` 已补齐代码实际导入的 `langchain-huggingface`，并声明 UTF-8 编码，兼容中文 Windows 下的 pip。

## 页面操作

1. 使用原有启动方式启动服务，刷新页面。
2. 在左侧“模型服务商”选择平台，展开“连接配置”。
3. 检查 Base URL，输入该平台的 API Key，点击“保存连接并获取模型”。输入框以密码方式显示，提交后清空，不回填密钥。
4. 选择返回的模型，或手动填写模型 ID，点击“测试连接”。测试会发出一次实际模型请求，可能产生少量费用。
5. 点击“应用模型”，随后 RAG 和已有 Agent 的新对话请求使用此模型。查询改写和多轮问题补全也使用该请求选择的模型；后台文档摘要使用当前已应用的默认模型。
6. 切回 Ollama，选择本地模型并应用即可。各平台的连接配置独立保存，服务重启后仍有效。正在执行的请求使用开始时的配置快照。

“保存连接”及“测试连接”不会切换当前默认服务商，只有“应用模型”会切换。聊天历史沿用原有行为，切换模型后如需重新开始可清空对话。

## 支持范围

| 服务商 | 接入方式 |
| --- | --- |
| Ollama | 保留本地 `/api/chat`、`/api/generate`、`/api/tags` |
| OpenAI | OpenAI Chat Completions |
| DeepSeek | OpenAI 兼容接口 |
| 通义千问 / 阿里云百炼 | OpenAI 兼容接口，按控制台所在地区或工作空间修改地址 |
| 硅基流动 | OpenAI 兼容接口，可选择平台授权的多种模型 |
| 智谱 GLM | OpenAI 兼容接口 |
| Kimi / Moonshot | OpenAI 兼容接口 |
| Google Gemini | OpenAI 兼容接口 |
| OpenRouter | OpenAI 兼容接口，可选择平台授权的多种模型 |
| 自定义 | 任意提供 `/chat/completions` 的 OpenAI 兼容服务，如企业网关、vLLM 等 |

Base URL 填写接口根路径，例如 `https://api.deepseek.com` 或 `https://api.openai.com/v1`，不要附加 `/chat/completions`，不要把密钥放入地址。预置地址可编辑，具体地区、工作空间及平台迁移以账号控制台为准。

模型列表来自服务商 `/models`，会反映账号可见的模型；列表可能包含 Embedding、图像等非对话模型，请选择支持 Chat Completions 的文本模型。部分平台不提供模型列表，或要求填写部署/接入点 ID，此时可手动输入，并通过“测试连接”验证。列表可见不等于账号已开通调用权限。

已有 Agent 需要模型支持工具调用（Function Calling）；普通 RAG 不要求该能力。不支持工具的模型返回服务错误时会显示提示。原生 Anthropic Messages 协议未实现；Claude 等可通过提供 OpenAI 兼容接口的网关接入。

## 配置及接口

聊天密钥保存在 `MODEL_CONFIG_PATH` 指定的文件；通过当前双击启动器运行时为 `config/model_config.json`。向量密钥独立保存在 `config/embedding_config.json`（`EMBEDDING_CONFIG_PATH`）。直接运行 main.py 时，默认配置文件位于源码目录。该文件不挂载到静态目录，并已加入 `.gitignore`。配置 API 仅返回 `api_key_configured` 布尔值，不返回密钥。修改 Base URL 时会清除旧密钥，需要重新输入；留空保留当前地址的密钥，可用“清除已保存密钥”删除。

这是后端本地配置文件，并非加密保险箱。Windows 使用目录 ACL 控制文件读取权限，POSIX 写入时权限为 0600。沿用现有应用的访问权限模型，没有新增登录系统；能够访问本服务的用户可以使用或管理模型配置，因此应继续在可信环境中运行。设置接口阻止跨源浏览器访问，但不替代服务端认证。

| 接口 | 用途 |
| --- | --- |
| `GET /api/model-config` | 读取服务商配置及密钥配置状态 |
| `PUT /api/model-config` | 保存 `provider`、`base_url`、可选 `api_key`、`model`；`activate=true` 应用默认模型 |
| `GET /api/models?provider=deepseek` | 使用后端密钥获取指定平台的模型列表 |
| `POST /api/model-test` | 用 `provider`、`model` 测试一次真实聊天调用 |
| `GET /api/embedding-config` | 返回向量配置、当前生效模型和空间标识，隐藏密钥 |
| `PUT /api/embedding-config` | 保存向量连接；activate=true 时实际测试后才应用 |
| `GET /api/embedding-models` | 获取向量模型候选列表，支持手动输入 |
| `POST /api/embedding-test` | 调用向量接口并返回实际维度 |
| `POST /api/chat` | 原有请求增加可选 `provider`；不传则使用后端默认配置 |
| `POST /api/agent/chat` | 同上，现有 Agent 使用统一适配层 |

`stream_answer`、`_rewrite_query`、`_generate_summary`、`build_contextual_query` 和 Agent 共用 `llm_client.py`。现有 Ollama 的上下文长度、温度等参数继续传递；API 模式采用服务商默认采样参数，避免对不支持温度参数的模型发送无效字段。Embedding 与 Chat 独立配置，支持 Ollama 或 OpenAI 兼容 Embedding API。上传和检索使用同一个已生效向量空间，聊天模型切换不会改变向量空间。

上游错误仅显示状态码和通用提示，不将响应正文、请求头或密钥返回页面。凭证配置格式错误的校验响应也不回显输入。

## 验证

在已安装项目依赖的 Python 环境中运行：

```powershell
python -m unittest discover -s tests -v
python -m py_compile main.py rag_engine.py agent_engine.py llm_client.py
node tests/model_settings.test.js
```

自动测试使用模拟网络响应，不会调用收费 API，也不会访问现有向量库。真实验收请依次选择 Ollama 和一个已授权 API 模型，测试连接、上传文档、检索提问、多轮追问及 Agent 工具调用，并确认页面能够展示原有检索来源。
