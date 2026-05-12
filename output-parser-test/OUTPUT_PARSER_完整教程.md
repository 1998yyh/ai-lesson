# LangChain Output Parser 与结构化输出完整教程

> 本文档基于 `output-parser-test` 模块代码分析 + 联网搜索资料整理

---

## 一、模块概述

`output-parser-test` 模块系统地演示了 LangChain.js 中从 LLM 获取结构化输出的**四种递进方式**，以及**四种流式场景**的处理方法。所有示例使用阿里云通义千问（DashScope）作为 LLM 后端。

### 文件清单

| 文件 | 主题 | 难度 |
|------|------|------|
| `normal.mjs` | 最原始方式：prompt 要求 JSON + 手动 JSON.parse | ⭐ |
| `output-parser.mjs` | JsonOutputParser + StructuredOutputParser | ⭐⭐ |
| `output-parser2.mjs` | StructuredOutputParser + 复杂嵌套 Zod Schema | ⭐⭐⭐ |
| `output-parser3.mjs` | Tool/Function Calling + withStructuredOutput | ⭐⭐⭐⭐ |
| `stream-basic.mjs` | 基础流式输出（打字机效果） | ⭐ |
| `stream-nomal.mjs` | 普通流式输出（简洁版） | ⭐ |
| `stream-output-parser.mjs` | 流式 + StructuredOutputParser 结合 | ⭐⭐ |
| `stream-tool-calls.mjs` | 流式 + Tool Calls（concat 拼接） | ⭐⭐⭐ |
| `stream-structured.mjs` | 流式 + withStructuredOutput | ⭐⭐⭐ |
| `stream-manual.mjs` | 手动拼接 chunk（完全控制） | ⭐⭐⭐⭐ |

---

## 二、结构化输出的四种方式（递进）

### 方式一：Prompt 硬要求 + 手动 JSON.parse

**文件：** `normal.mjs`

**原理：** 在 prompt 中明确要求模型返回 JSON 格式，然后对 `response.content` 直接 `JSON.parse`。

```javascript
const question = "请以 JSON 格式返回...包含以下字段：name、birth_year...";
const response = await model.invoke(question);
const jsonResult = JSON.parse(response.content); // 直接解析
```

**优点：** 简单直接，零依赖。

**缺点：**
- 模型可能返回 ` ```json ... ``` ` 包裹的内容，导致 `JSON.parse` 失败
- 模型可能不听话，返回非 JSON 内容
- 没有 Schema 校验，数据结构不可控

**适用场景：** 快速原型、一次性脚本。

---

### 方式二：OutputParser 自动解析

**文件：** `output-parser.mjs`

**原理：** 使用 LangChain 内置的 `JsonOutputParser` 或 `StructuredOutputParser`，自动处理 markdown 代码块剥离、JSON 解析、Schema 校验。

#### 2a. JsonOutputParser

```javascript
import { JsonOutputParser } from '@langchain/core/output_parsers';

const jsonParser = new JsonOutputParser();
const chain = prompt.pipe(model).pipe(jsonParser);
const result = await chain.invoke({ query, format_instructions });
// result 已经是 JS 对象
```

**内部原理（源码）：**
1. `BaseLLMOutputParser.invoke()` 从 AIMessage 提取 content 文本
2. `JsonOutputParser.parse()` 调用 `parseJsonMarkdown(text)`
3. `parseJsonMarkdown` 找到 ` ``` ` 标记 → 截取中间内容 → `JSON.parse`

#### 2b. StructuredOutputParser + Zod

```javascript
import { StructuredOutputParser } from '@langchain/core/output_parsers';
import { z } from 'zod';

const schema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
});

const parser = StructuredOutputParser.fromZodSchema(schema);
```

**比 JsonOutputParser 多了两步：**
1. 字符串内换行符处理（避免 JSON.parse 报错）
2. **Zod Schema 校验** — 确保数据结构符合预期

**`getFormatInstructions()` 的作用：** 生成一段引导词注入 prompt，告诉模型应该返回什么结构的 JSON。

---

### 方式三：Tool/Function Calling 实现结构化输出

**文件：** `output-parser3.mjs`

**核心区别：**
```
┌──────────────────────────────────────────────────────────┐
│  OutputParser:  模型返回文本 → 你来解析 JSON             │
│  Tool 方式:     模型返回 tool_calls → 天然就是结构化的    │
└──────────────────────────────────────────────────────────┘
```

#### 3a. 手动 bindTools（"假工具"技巧）

```javascript
import { tool } from '@langchain/core/tools';

// 定义一个永远不会执行的"假工具"，借用 Function Calling 机制
const extractScientist = tool(
  async (input) => JSON.stringify(input), // 占位函数
  { name: 'extract_scientist_info', schema: scientistSchema }
);

const modelWithTools = model.bindTools([extractScientist]);
const response = await modelWithTools.invoke("...");
const result = response.tool_calls[0].args; // 已经是对象！
```

#### 3b. withStructuredOutput（推荐）

```javascript
const structuredModel = model.withStructuredOutput(scientistSchema);
const result = await structuredModel.invoke("...");
// 直接返回符合 schema 的 JS 对象，一步到位
```

#### 3c. withStructuredOutput + includeRaw（调试模式）

```javascript
const structuredModel = model.withStructuredOutput(schema, { includeRaw: true });
const response = await structuredModel.invoke("...");
// response.raw — 原始 AIMessage
// response.parsed — 解析后的结构化对象
```

---

### 四种方式对比总结

| 方式 | 原理 | 可靠性 | 推荐度 |
|------|------|--------|--------|
| Prompt + JSON.parse | 文本输出 → 手动解析 | 低 | ⭐ |
| OutputParser | 文本输出 → 自动解析 + 校验 | 中 | ⭐⭐ |
| bindTools（手动） | 模型原生 tool_calls | 高 | ⭐⭐⭐ |
| withStructuredOutput | 封装 bindTools + 提取 | 高 | ⭐⭐⭐⭐ |

---

## 三、流式输出的四种场景

### 场景一：基础流式（打字机效果）

**文件：** `stream-basic.mjs` / `stream-nomal.mjs`

```javascript
const stream = await model.stream("你的问题");
for await (const chunk of stream) {
  process.stdout.write(chunk.content); // 不换行，打字机效果
}
```

**核心概念：**
- `model.stream()` 返回异步迭代器（AsyncIterator）
- 每个 chunk 是 `AIMessageChunk` 对象
- `invoke` = 等全部生成完再返回；`stream` = 边生成边返回

**适用场景：** 聊天界面、长文本生成、提升用户体验。

---

### 场景二：流式 + OutputParser

**文件：** `stream-output-parser.mjs`

```javascript
const stream = await model.stream(prompt);
let fullContent = '';
for await (const chunk of stream) {
  fullContent += chunk.content;
  process.stdout.write(chunk.content); // 边流式显示
}
const result = await parser.parse(fullContent); // 等完了再解析
```

**策略：** 流式显示给用户看 → 全部接收完 → 再用 Parser 解析。兼顾用户体验和结构化需求。

---

### 场景三：流式 + Tool Calls（concat 拼接）

**文件：** `stream-tool-calls.mjs` / `stream-structured.mjs`

**问题：** tool_calls 数据分散在多个 chunk 里，需要拼接。

```javascript
import { concat } from '@langchain/core/utils/stream';

let finalMessage = null;
for await (const chunk of stream) {
  finalMessage = finalMessage === null ? chunk : concat(finalMessage, chunk);
}
const result = finalMessage.tool_calls[0].args;
```

**关键函数 `concat()`：**
- 来自 `@langchain/core/utils/stream`
- 智能合并 content、tool_calls、additional_kwargs 等字段
- 最终得到完整的 AIMessage，跟 invoke 返回的一样

---

### 场景四：手动拼接 chunk

**文件：** `stream-manual.mjs`

**完全控制拼接逻辑，可以：**
- 实时显示拼接进度（"已接收 3/5 个字段"）
- 自定义合并策略
- 提前使用部分数据

```javascript
let toolCallsBuffer = {};
for await (const chunk of stream) {
  if (chunk.tool_calls?.length > 0) {
    for (const toolCall of chunk.tool_calls) {
      const index = toolCall.index ?? 0;
      if (!toolCallsBuffer[index]) toolCallsBuffer[index] = { name: "", args: {} };
      if (toolCall.name) toolCallsBuffer[index].name = toolCall.name;
      if (toolCall.args) toolCallsBuffer[index].args = { ...toolCallsBuffer[index].args, ...toolCall.args };
    }
  }
}
```

---

### 流式场景选择建议

| 场景 | 推荐方式 |
|------|----------|
| 聊天界面（打字机效果） | `stream-basic`，用 `model.stream()` |
| Agent 工具调用循环 | **直接用 invoke**，不用 stream |
| 结构化输出 | **直接用 invoke**，不用 stream |
| 需要实时显示进度 | `stream-manual` 或 `concat` + 计数器 |

---

## 四、源码架构解析

### OutputParser 继承体系

```
Runnable（万物基类，支持 .pipe() 链式调用）
  └── BaseLLMOutputParser（invoke: AIMessage → 提取 text → parseResult）
       └── BaseOutputParser（parseResult 默认调用 parse(text)）
            ├── JsonOutputParser（parse → parseJsonMarkdown → JSON.parse）
            └── StructuredOutputParser（正则剥代码块 → JSON.parse → Zod 校验）
```

### LCEL 管道执行流程

```
prompt.invoke({ query, format_instructions })
  → 生成消息数组 [SystemMessage, HumanMessage]
  → model.invoke(messages)
  → 返回 AIMessage { content: "```json\n{...}\n```" }
  → parser.invoke(aiMessage)
  → 提取 content → parse(text) → 剥离代码块 → JSON.parse → Zod 校验
  → 返回 JS 对象 ✅
```

### Partial JSON Parser（流式核心）

`parsePartialJson` 是一个**手写的递归下降 JSON 解析器**，能解析不完整的 JSON。

- `parseValue()` → 根据首字符分发到 `parseObject()`、`parseArray()`、`parseString()`、`parseNumber()`
- 遇到输入截断时，返回已解析的部分而不是报错
- 用途：流式返回时实时更新 UI

---

## 五、最佳实践（2024-2025）

### 推荐方案选择

| 场景 | 推荐方案 | 理由 |
|------|----------|------|
| 模型支持 Tool Calling | `withStructuredOutput` | 最可靠、最简洁 |
| 模型不支持 Tool Calling | `StructuredOutputParser` + Zod | 文本解析 + 校验兜底 |
| 简单 JSON 提取 | `JsonOutputParser` | 轻量、够用 |
| 流式聊天 | `model.stream()` + 打字机 | 用户体验好 |
| 需要调试 | `withStructuredOutput({ includeRaw: true })` | 看到原始响应 |

### 关键技巧

1. **始终用 `.describe()` 描述 Zod 字段** — 帮助模型理解每个字段含义
2. **使用 `temperature: 0`** — 结构化输出场景需要确定性
3. **错误处理** — 生产环境用 `OutputFixingParser` 或 `.withRetry()` 兜底
4. **不要过度使用流式** — 工具调用和结构化输出场景，invoke 更合适
5. **DashScope Embedding 限制** — 每批最多 10 条输入（batchSize: 10）

### 迁移建议

- **2024+ 新项目**：优先使用 `withStructuredOutput`，它是 LangChain 官方推荐方案
- **旧项目**：`StructuredOutputParser` 仍然可用，但建议逐步迁移
- **@langchain/core 0.2+**：大多数 Chat Model 原生支持 `.withStructuredOutput()`

---

## 六、依赖说明

```json
{
  "@langchain/openai": "LLM 调用（ChatOpenAI）",
  "@langchain/core": "OutputParser、Prompt、Tool 等核心模块",
  "zod": "Schema 定义与校验",
  "dotenv": "环境变量加载"
}
```

---

## 七、快速运行

```bash
# 在项目根目录
pnpm install

# 结构化输出系列（递进）
node output-parser-test/src/normal.mjs
node output-parser-test/src/output-parser.mjs
node output-parser-test/src/output-parser2.mjs
node output-parser-test/src/output-parser3.mjs

# 流式输出系列（递进）
node output-parser-test/src/stream-basic.mjs
node output-parser-test/src/stream-nomal.mjs
node output-parser-test/src/stream-output-parser.mjs
node output-parser-test/src/stream-tool-calls.mjs
node output-parser-test/src/stream-structured.mjs
node output-parser-test/src/stream-manual.mjs
```

---

## 参考资料

- [LangChain.js 结构化输出文档](https://js.langchain.com/docs/concepts/structured_outputs)
- [LangChain.js 结构化输出 How-to](https://js.langchain.com/docs/how_to/structured_output)
- [LangChain.js API 参考](https://api.js.langchain.com/)
- [Zod 官方文档](https://zod.dev/)
- [DashScope OpenAI 兼容模式文档](https://help.aliyun.com/zh/model-studio/developer-reference/compatibility-of-openai-with-dashscope)
