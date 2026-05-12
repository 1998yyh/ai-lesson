# Output Parser 原理解析

## `@langchain/core/output_parsers` 源码分析

### 核心架构：三层继承

```
Runnable（LangChain 万物基类，支持 .pipe() 链式调用）
  └── BaseLLMOutputParser（定义 invoke：接收 AIMessage → 提取 text → 传给 parseResult）
       └── BaseOutputParser（parseResult 默认调用 parse(text)）
            ├── JsonOutputParser（parse 调用 parseJsonMarkdown）
            └── StructuredOutputParser（parse 用正则剥代码块 + JSON.parse + Zod 校验）
```

---

### 1. `JsonOutputParser` 的 parse 原理

源码就一行：

```javascript
async parse(text) {
  return parseJsonMarkdown(text, JSON.parse);
}
```

而 `parseJsonMarkdown`（`@langchain/core/dist/utils/json.js`）的实现：

```javascript
function parseJsonMarkdown(s, parser = parsePartialJson) {
  s = s.trim();
  // 1. 找第一个 ``` 的位置
  const firstFenceIndex = s.indexOf("```");
  // 2. 没有代码块？直接 parse
  if (firstFenceIndex === -1) return parser(s);
  // 3. 跳过 ```json 或 ``` 后面的换行
  let contentAfterFence = s.substring(firstFenceIndex + 3);
  if (contentAfterFence.startsWith("json\n")) contentAfterFence = contentAfterFence.substring(5);
  else if (contentAfterFence.startsWith("json")) contentAfterFence = contentAfterFence.substring(4);
  else if (contentAfterFence.startsWith("\n")) contentAfterFence = contentAfterFence.substring(1);
  // 4. 找到闭合的 ```，截取中间内容
  const closingFenceIndex = contentAfterFence.indexOf("```");
  let finalContent = contentAfterFence;
  if (closingFenceIndex !== -1) finalContent = contentAfterFence.substring(0, closingFenceIndex);
  // 5. 交给 parser（默认 JSON.parse）
  return parser(finalContent.trim());
}
```

**本质：找到 ` ``` ` 标记 → 截取中间内容 → JSON.parse。**

---

### 2. `StructuredOutputParser` 多了什么？

```javascript
async parse(text) {
  const trimmedText = text.trim();
  // 1. 正则提取代码块内容
  const escapedJson = (
    trimmedText.match(/^```(?:json)?\s*([\s\S]*?)```/)?.[1] ||
    trimmedText.match(/```json\s*([\s\S]*?)```/)?.[1] ||
    trimmedText
  )
  // 2. 处理字符串内的换行符（避免 JSON.parse 炸）
  .replace(/"([^"\\]*(\\.[^"\\]*)*)"/g, (_match, capturedGroup) => {
    return `"${capturedGroup.replace(/\n/g, "\\n")}"`;
  })
  .replace(/\n/g, "");
  // 3. JSON.parse + Zod schema 校验！
  return await interopParseAsync(this.schema, JSON.parse(escapedJson));
}
```

比 `JsonOutputParser` 多了两步：
- **字符串内换行处理** — 把 JSON 字符串值里的真实换行符替换成 `\n` 转义
- **Zod schema 校验** — `interopParseAsync(this.schema, ...)` 就是调用 `zod.parseAsync()`，校验数据结构是否符合预期

---

### 3. Partial JSON Parser（流式支持）

`parsePartialJson`（`utils/json.js`）是一个**手写的递归下降 JSON 解析器**，能解析**不完整的 JSON**。

用途：流式返回时 JSON 还没输出完，它就能解析已有的部分，实时更新 UI。

核心逻辑：
- `parseValue()` → 根据首字符分发到 `parseObject()`、`parseArray()`、`parseString()`、`parseNumber()`
- 遇到输入截断时（`pos >= buffer.length`），返回已解析的部分而不是报错
- 先尝试 `JSON.parse()`，失败后才走递归下降解析

---

### 4. 如何嵌入 LCEL 管道

因为 `BaseOutputParser` 继承自 `Runnable`，所以它有 `invoke()` 方法：

```javascript
// BaseLLMOutputParser.invoke()
async invoke(input, options) {
  // input 是 AIMessage 时：
  // 1. 提取 text（message.content）
  // 2. 调用 parseResult([{ message, text }])
  // 3. parseResult 内部调用 parse(text)
  // 4. 返回解析后的 JS 对象
}
```

所以 `prompt.pipe(model).pipe(parser)` 的执行流程：

```
prompt.invoke({ query, format_instructions })
  → 生成完整的消息数组 [SystemMessage, HumanMessage]
  → model.invoke(messages)
  → 返回 AIMessage { content: "```json\n{...}\n```" }
  → parser.invoke(aiMessage)
  → 提取 content → parse(text) → 剥离代码块 → JSON.parse
  → 返回 JS 对象 ✅
```

---

### 5. `getFormatInstructions()` 的作用

每个 Parser 都提供一个 `getFormatInstructions()` 方法，返回一段提示词注入到 prompt 中，引导模型输出规范格式：

- **`JsonOutputParser`**：返回空字符串（不做额外引导）
- **`StructuredOutputParser`**：返回详细的 JSON Schema 说明 + 示例，告诉模型必须输出符合 schema 的 JSON

---

## 总结对比

| 层次 | 职责 |
|------|------|
| `Runnable` | 提供 `.pipe()` 链式调用能力 |
| `BaseLLMOutputParser.invoke()` | 从 AIMessage 中提取文本 |
| `BaseOutputParser.parseResult()` | 把文本交给 `parse()` |
| `JsonOutputParser.parse()` | 剥离 ` ```json ``` ` → JSON.parse |
| `StructuredOutputParser.parse()` | 剥离代码块 → JSON.parse → **Zod 校验** |

**核心原理：正则/字符串截取去掉 markdown 包装，然后 JSON.parse。** LangChain 把它封装成 Runnable 嵌入管道，加了流式支持和 schema 校验。
