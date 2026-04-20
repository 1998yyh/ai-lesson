import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { tool } from '@langchain/core/tools';
import { HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import fs from 'node:fs/promises';
import { z } from 'zod';
import { randomUUID } from 'node:crypto';

// ============================================================
// 1. 工具处理函数
// ============================================================

const toolHandlers = {
  read_file: async ({ filePath }) => {
    const content = await fs.readFile(filePath, 'utf-8');
    console.log(`  [read_file] ${filePath} (${content.length} 字节)`);
    return `文件内容:\n${content}`;
  },
  write_file: async ({ filePath, content }) => {
    const text = String(content ?? '');
    await fs.writeFile(filePath, text);
    console.log(`  [write_file] ${filePath} (${text.length} 字节)`);
    return `成功写入 ${filePath}，共 ${text.length} 字节`;
  },
};

// ============================================================
// 2. 注册工具描述（给模型看）
// ============================================================

const tools = [
  tool(toolHandlers.read_file, {
    name: 'read_file',
    description: '读取文件内容，输入文件路径。',
    schema: z.object({ filePath: z.string() }),
  }),
  tool(toolHandlers.write_file, {
    name: 'write_file',
    description: '写入文件内容，输入文件路径和内容。',
    schema: z.object({
      filePath: z.string().describe('文件路径'),
      content: z.string().describe('要写入的完整内容'),
    }),
  }),
];

// ============================================================
// 3. 创建模型 —— 关键：用 tool_choice: "required" 强制模型调用工具
// ============================================================

const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME || 'qwen3-coder-next',
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: { baseURL: process.env.DASHSCOPE_BASE_URL },
});

// bindTools 第二个参数可以指定 toolChoice
// "required" = 强制模型必须调用一个工具
const modelWithTools = model.bindTools(tools);

// ============================================================
// 4. 安全解析工具参数
// ============================================================

function safeParseArgs(args) {
  if (typeof args === 'object' && args !== null) return args;
  if (typeof args !== 'string') return null;
  try { return JSON.parse(args); } catch {}
  try {
    const parsed = new Function(`return (${args})`)();
    if (typeof parsed === 'object' && parsed !== null) return JSON.parse(JSON.stringify(parsed));
  } catch {}
  return null;
}

// ============================================================
// 5. 从 response 中提取工具调用（四层兜底）
// ============================================================

function extractToolCalls(response) {
  const calls = [];

  // 层 1: tool_calls（LangChain 正常解析）
  for (const tc of response.tool_calls || []) {
    calls.push({ id: tc.id, name: tc.name, args: tc.args });
  }

  // 层 2: invalid_tool_calls（参数格式不标准）
  for (const tc of response.invalid_tool_calls || []) {
    const parsed = safeParseArgs(tc.args);
    console.log(`  [修复 invalid] ${tc.name}: "${tc.args}" => ${JSON.stringify(parsed)}`);
    calls.push({ id: tc.id, name: tc.name, args: parsed || {} });
  }

  // 层 3: additional_kwargs 里的原始 tool_calls
  if (calls.length === 0 && response.additional_kwargs?.tool_calls?.length > 0) {
    for (const rawTc of response.additional_kwargs.tool_calls) {
      const fn = rawTc.function;
      if (!fn) continue;
      const parsed = safeParseArgs(fn.arguments);
      console.log(`  [兜底 kwargs] ${fn.name} => ${JSON.stringify(parsed)}`);
      if (parsed) calls.push({ id: rawTc.id, name: fn.name, args: parsed });
    }
  }

  // 层 4: 文本兜底 —— 模型没调工具，但文本里写了工具调用的描述
  // 匹配模式: read_file({ ... }) 或 write_file({ ... })
  if (calls.length === 0 && typeof response.content === 'string') {
    const toolCallRegex = /(read_file|write_file)\s*\(\s*(\{[\s\S]*?\})\s*\)/g;
    let match;
    while ((match = toolCallRegex.exec(response.content)) !== null) {
      const name = match[1];
      const argsStr = match[2];
      const parsed = safeParseArgs(argsStr);
      console.log(`  [文本提取] ${name}: "${argsStr.slice(0, 80)}..." => ${JSON.stringify(parsed)}`);
      if (parsed) {
        calls.push({ id: `text_${randomUUID()}`, name, args: parsed });
      }
    }
  }

  return calls;
}

// ============================================================
// 6. 执行工具
// ============================================================

async function executeToolCall({ id, name, args }) {
  const handler = toolHandlers[name];
  if (!handler) return { id, name, result: `错误: 未知工具 ${name}` };
  try {
    const result = await handler(args);
    return { id, name, result };
  } catch (error) {
    return { id, name, result: `错误: ${error.message}` };
  }
}

// ============================================================
// 7. 主流程
// ============================================================

const messages = [
  new SystemMessage(`你是一个代码助手，拥有 read_file 和 write_file 两个工具。

规则：
- 禁止直接输出分析结果，所有内容必须通过调用 write_file 工具写入文件
- write_file 的 content 参数必须包含完整的分析内容（至少500字），不能只写一句总结或占位文本
- 先 read_file 读取文件，拿到内容后在 write_file 的 content 中写入完整分析
- 每次只调用一个工具

示例：
用户: "读取 a.txt 并把分析写到 b.md"
步骤1: 调用 read_file({ filePath: "a.txt" })
步骤2: 拿到内容后，调用 write_file({ filePath: "b.md", content: "# a.txt 代码分析\n\n## 概述\n这段代码实现了...\n\n## 详细分析\n...\n\n## 总结\n..." })
`),
  new HumanMessage('请读取 src/tool-file-read.mjs 文件内容并详细解释这段代码的功能和逻辑，将完整的分析结论写到 result.md 中'),
];

const MAX_TURNS = 10;
let response = await modelWithTools.invoke(messages);
messages.push(response);

let hasWrittenFile = false;

for (let turn = 0; turn < MAX_TURNS; turn++) {
  const toolCalls = extractToolCalls(response);

  if (toolCalls.length === 0) {
    if (!hasWrittenFile) {
      console.log('\n[兜底] 模型未调用工具，追加提示');
      messages.push(new HumanMessage('请继续。你必须调用工具完成任务，不要只用文字描述。直接调用工具，不要解释。'));
      response = await modelWithTools.invoke(messages);
      messages.push(response);
      continue;
    }
    break;
  }

  console.log(`\n=== 第 ${turn + 1} 轮，${toolCalls.length} 个工具调用 ===`);

  const results = await Promise.all(toolCalls.map(executeToolCall));

  for (const { name } of results) {
    if (name === 'write_file') hasWrittenFile = true;
  }

  for (const { id, result } of results) {
    messages.push(new ToolMessage({ content: result, tool_call_id: id }));
  }

  response = await modelWithTools.invoke(messages);
  messages.push(response);
}

console.log('\n=== 最终回复 ===');
console.log(response.content);
