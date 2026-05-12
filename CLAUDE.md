# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

AI/LLM 教学示例项目，演示 LangChain.js 框架下的不同 AI 应用模式，从基础调用逐步递进到完整 Agent 和 RAG 系统。LLM 后端为阿里云通义千问 (DashScope)，通过 OpenAI 兼容接口调用。**面向学习者**：所有代码使用详细中文注释，注释风格偏教程讲解而非简短备注。

## 运行命令

```bash
pnpm install

# 模块 1: tool-test — 基础 LLM 调用与工具绑定
node tool-test/src/hello-langchain.mjs          # 最简 LLM 调用
node tool-test/src/tool-file-read.mjs            # Tool Use + 四层兜底解析
node tool-test/src/tool-file-read-original.mjs   # tool-file-read 的简化版（两层兜底）

# 模块 2: mini-cursor — Agent 自主循环
node mini-cursor/src/mini-cursor.mjs             # 迷你 Cursor Agent（会创建真实文件/执行命令）

# 模块 3: mcp-tools — MCP 协议
node mcp-tools/src/langchain-mcp-test.mjs        # LangChain MCP 适配器 + 自定义 Server
node mcp-tools/src/mcp-test.mjs                  # MCP 多 Server（自定义 + 高德地图 HTTP）

# 模块 4: rag-test — RAG 检索增强生成
node rag-test/src/hello-rag.mjs                  # 手写文档 → 向量化 → 检索 → 生成
node rag-test/src/loader-and-splitter.mjs        # 网页加载 + 文档分割 → RAG
```

无测试框架、无 lint、无构建步骤。所有文件均为 `.mjs`（ES Modules），直接用 Node.js 执行。

## 环境配置

根目录 `.env` 文件需包含：

| 变量名 | 用途 | 示例值 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 通义千问 API 密钥 | `sk-xxx` |
| `DASHSCOPE_BASE_URL` | DashScope OpenAI 兼容端点 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `MODEL_NAME` | 聊天模型名 | `qwen-plus` |
| `EMBEDDINGS_MODEL_NAME` | 向量模型名（仅 rag-test 使用） | `text-embedding-v3` |
| `AMAP_MAPS_API_KEY` | 高德地图 API 密钥（仅 mcp-test.mjs 使用） | `xxx` |

所有模块通过 `dotenv/config` 自动加载根目录 `.env`。

## 架构与模块详解

四个递进的独立子模块，每个模块演示一种 AI 应用模式：

### 1. tool-test/ — 基础 LLM 调用 + Tool Use

| 文件 | 说明 |
|---|---|
| `hello-langchain.mjs` | 最简示例：初始化 ChatOpenAI，调用 `model.invoke()` 获取回复 |
| `tool-file-read-original.mjs` | Tool Use 基础版：定义 read_file/write_file 工具，用 `bindTools` 绑定，两层兜底（`tool_calls` + `invalid_tool_calls`） |
| `tool-file-read.mjs` | Tool Use 增强版：**四层兜底解析策略**处理通义千问非标准输出 |

**四层兜底解析策略**（`extractToolCalls` 函数，是本项目的关键参考）：
1. `response.tool_calls` — LangChain 标准解析结果
2. `response.invalid_tool_calls` — LangChain 标记为无效的调用（参数格式不标准），尝试 `safeParseArgs` 修复
3. `response.additional_kwargs.tool_calls` — 原始 OpenAI 格式的 tool_calls（LangChain 未识别时的后备）
4. 文本正则提取 — 模型在 content 中以文本形式写出的工具调用（如 `read_file({ filePath: "..." })`）

`safeParseArgs` 先尝试 `JSON.parse`，失败后用 `new Function()` 解析 JS 对象字面量（处理单引号/无引号 key 等非标准 JSON）。

### 2. mini-cursor/ — 迷你版 Cursor IDE Agent

| 文件 | 说明 |
|---|---|
| `mini-cursor.mjs` | Agent 主循环入口，包含 SystemPrompt 和 case 任务 |
| `all-tools.mjs` | 4 个工具定义：read_file, write_file, execute_command, list_directory |
| `node-exec.mjs` | 独立的命令执行测试脚本 |

**Agent 循环**：`runAgentWithTools(query, maxIterations=30)` — 每轮调用 LLM，若有 tool_calls 则执行并将 ToolMessage 回填，无 tool_calls 时结束。

**注意**：默认 case 会创建真实的 React 项目（`pnpm create vite`），执行 `pnpm install` 和 `pnpm run dev`，会在当前目录下产生 `react-todo-app/` 目录。`execute_command` 使用 `spawn` 实时输出且带 `shell: true`。`write_file` 会自动 `mkdir -p` 创建父目录。

### 3. mcp-tools/ — MCP 协议示例

| 文件 | 说明 |
|---|---|
| `my-mcp-server.mjs` | 自定义 MCP Server（stdio 传输），注册了 `query_user` 工具和 `docs://guide` 资源 |
| `langchain-mcp-test.mjs` | MCP Client：连接自定义 Server，演示**资源读取**（`listResources` + `readResource`）和工具调用 |
| `mcp-test.mjs` | MCP Client：同时连接**自定义 Server** + **高德地图 Streamable HTTP Server**，演示多 Server 场景 |

**关键区别**：
- `langchain-mcp-test.mjs` — 演示 MCP Resource 能力，将资源内容注入为 SystemMessage
- `mcp-test.mjs` — 演示 MultiServerMCPClient 连接多个 Server（stdio + HTTP），无 Resource 读取

**注意**：`my-mcp-server.mjs` 中使用硬编码的模拟用户数据库。两个客户端脚本中 `my-mcp-server.mjs` 的路径使用了**绝对路径**（`/Users/hao.yang/...`），如需在其他机器运行需修改。

### 4. rag-test/ — RAG 检索增强生成

| 文件 | 说明 |
|---|---|
| `hello-rag.mjs` | 基础 RAG：手动构造 7 篇 Document（程序员故事）→ MemoryVectorStore → 检索 → LLM 生成 |
| `loader-and-splitter.mjs` | 进阶 RAG：CheerioWebBaseLoader 从掘金文章抓取 → RecursiveCharacterTextSplitter 分割 → 向量检索 → 生成 |
| `tiktoken-test.mjs` | 空文件（占位） |

**RAG 流程**：Document → Embedding（`OpenAIEmbeddings`）→ `MemoryVectorStore`（内存向量库）→ `asRetriever({ k })` → 检索 → 拼接 Prompt → LLM 回答。

**DashScope Embedding 限制**：`loader-and-splitter.mjs` 中设置了 `batchSize: 10`，因 DashScope embedding 接口限制每批最多 10 条输入。

## 共享模式

所有含 Agent 循环的模块（tool-test、mini-cursor、mcp-tools）遵循相同架构：

```
初始化 ChatOpenAI（通义千问）
    → 定义工具（LangChain tool() / MCP getTools()）
    → model.bindTools(tools)
    → 循环：LLM 推理 → 提取 tool_calls → 执行工具 → ToolMessage 回填 → 再次推理
    → 无 tool_calls 时结束
```

消息类型统一使用 LangChain 的四种：`SystemMessage`、`HumanMessage`、`AIMessage`（模型返回）、`ToolMessage`。

## 依赖管理

- **根 `package.json`**（`type: "commonjs"`）安装所有依赖，子模块各自也有 `package.json` 但共享根级 `node_modules`
- 子模块的 `package.json` 仅声明该模块用到的子集，不单独安装
- 核心依赖：`@langchain/openai`（LLM+Embedding）、`@langchain/core`（基础类）、`@langchain/classic`（MemoryVectorStore）、`@langchain/community`（CheerioWebBaseLoader）、`@langchain/mcp-adapters`（MCP 桥接）、`@langchain/textsplitters`（文本分割）
- 工具库：`@modelcontextprotocol/sdk`（MCP 协议）、`zod`（Schema）、`cheerio`（HTML 解析）、`chalk`（终端着色）、`dotenv`（环境变量）、`js-tiktoken`（token 计数）

## 编码规范

- 纯 JavaScript ES Modules（`.mjs` 后缀），无 TypeScript
- 中文注释，风格详细，面向初学者解释原理（如"为什么要切片""什么是向量"）
- 无 lint 配置，无格式化工具
- 文件结构：每个模块 `src/` 目录下平铺所有源文件，无嵌套
- 工具定义统一使用 `@langchain/core/tools` 的 `tool()` 函数 + `zod` schema
- 环境变量统一在文件顶部 `import 'dotenv/config'` 加载
