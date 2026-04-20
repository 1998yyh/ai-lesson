import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { tool } from '@langchain/core/tools';
import { HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import fs from 'node:fs/promises';
import { z } from 'zod';

const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME || "qwen3-coder-next",
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

const readFileTool = tool(
  async ({ filePath }) => {
    const content = await fs.readFile(filePath, 'utf-8');
    console.log(`  [工具调用] read_file("${filePath}") - 成功读取 ${content.length} 字节`);
    return `文件内容:\n${content}`;
  },
  {
    name: 'read_file',
    description: '用此工具来读取文件内容。当用户要求读取文件、查看代码、分析文件内容时，调用此工具。输入文件路径（可以是相对路径或绝对路径）。',
    schema: z.object({
      filePath: z.string().describe('要读取的文件路径'),
    }),
  }
);

const writeFileTool = tool(
  async ({ filePath, content }) => {
    await fs.writeFile(filePath, content);
    console.log(`  [工具调用] write_file("${filePath}") - 成功写入 ${content.length} 字节`);
    return `文件内容:\n${content}`;
  },
  {
    name: 'write_file',
    description: '用此工具来写入文件内容。当用户要求写入文件、修改代码、保存文件时，调用此工具。输入文件路径（可以是相对路径或绝对路径）和要写入的内容。',
    schema: z.object({
      filePath: z.string().describe('要写入的文件路径'),
      content: z.string().describe('要写入的内容'),
    }),
  }
);

const tools = [
  readFileTool,
  writeFileTool
];

const modelWithTools = model.bindTools(tools);

/**
 * LangChain 消息类型有四种：
 *   SystemMessage — 设定 AI 角色、能力和行为规范
 *   HumanMessage  — 用户输入的信息
 *   AIMessage     — AI 的回复信息
 *   ToolMessage   — 调用工具后的结果返回
 */

const messages = [
  new SystemMessage(`你是一个代码助手，拥有两个工具：read_file 和 write_file。

规则：
- 禁止直接输出分析结果，所有结果必须通过 write_file 写入文件
- 当用户要求读取文件时：先调用 read_file，再调用 write_file 将分析写入目标文件
- 每次只调用一个工具，等待结果后再决定下一步

示例流程：
用户: "读取 a.txt 并把分析写到 b.md"
1. 调用 read_file({ filePath: "a.txt" })
2. 拿到内容后，调用 write_file({ filePath: "b.md", content: "分析内容..." })
`),
  new HumanMessage('请读取 src/tool-file-read.mjs 文件内容并解释代码, 并将你的结论写到result.md中')
];

let response = await modelWithTools.invoke(messages);
messages.push(response);

// 兼容 Qwen：把 JS 对象字面量参数解析成对象
function parseArgs(argsStr) {
  if (typeof argsStr === 'object') return argsStr;
  try { return JSON.parse(argsStr); } catch {}
  try { return new Function(`return (${argsStr})`)(); } catch {}
  return null;
}

// 合并 tool_calls + invalid_tool_calls，返回统一列表
function getAllToolCalls(response) {
  const calls = [...(response.tool_calls || [])];

  for (const tc of response.invalid_tool_calls || []) {
    const args = parseArgs(tc.args);
    if (args) calls.push({ id: tc.id, name: tc.name, args });
  }

  return calls;
}

const MAX_TURNS = 10;
let retryWithoutTools = false; // 上一轮没有工具调用的标记

for (let turn = 0; turn < MAX_TURNS; turn++) {
  const toolCalls = getAllToolCalls(response);

  // 没有工具调用
  if (toolCalls.length === 0) {
    // 已经推过一次了，说明真做完了
    if (retryWithoutTools) break;
    retryWithoutTools = true;

    messages.push(new HumanMessage('请继续使用工具完成任务。'));
    response = await modelWithTools.invoke(messages);
    messages.push(response);
    continue;
  }

  retryWithoutTools = false;

  console.log(`\n[第${turn + 1}轮，${toolCalls.length} 个工具调用]`);

  // 执行所有工具调用
  const toolResults = await Promise.all(
    toolCalls.map(async (toolCall) => {
      const tool = tools.find(t => t.name === toolCall.name);
      if (!tool) {
        return `错误: 找不到工具 ${toolCall.name}`;
      }

      console.log(`  [执行工具] ${toolCall.name}(${JSON.stringify(toolCall.args)})`);
      try {
        const result = await tool.invoke(toolCall.args);
        return result;
      } catch (error) {
        return `错误: ${error.message}`;
      }
    })
  );

  // 将工具结果添加到消息历史
  toolCalls.forEach((toolCall, index) => {
    messages.push(
      new ToolMessage({
        content: toolResults[index],
        tool_call_id: toolCall.id,
      })
    );
  });

  // 再次调用模型，传入工具结果
  response = await modelWithTools.invoke(messages);
  messages.push(response);
}

console.log('\n[最终回复]');
console.log(response.content);
