import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';

/**
 * ============================================================
 * 场景四：手动拼接 chunk（完全控制）
 * ============================================================
 *
 * 如果你不想用 concat()，也可以完全手动拼接。
 *
 * 这在某些场景下很有用，比如：
 * - 你想实时显示部分结果（比如已经拼好的 args 字段）
 * - 你想自定义拼接逻辑（比如只拼接 content，忽略其他字段）
 * - 你想做进度提示（"已接收 50% 的数据"）
 * - 你想在拼接过程中做额外处理（比如过滤、转换）
 *
 * 手动拼接的核心：
 * - content: 直接字符串拼接
 * - tool_calls: 需要深度合并（name 只出现一次，args 逐步补充）
 *
 * 老王的建议：
 * 大部分时候用 concat() 就够了，别给自己找麻烦。
 * 只有在需要完全控制拼接逻辑的时候，才手动拼接。
 * ============================================================
 */

// ==================== 初始化模型 ====================
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ==================== 定义工具 ====================

const scientistSchema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
  nationality: z.array(z.string()).describe("国籍列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表，至少3项"),
  famous_theory: z.string().describe("最著名的理论"),
});

const extractScientist = tool(
  async (input) => {
    return JSON.stringify(input);
  },
  {
    name: 'extract_scientist_info',
    description: '提取并结构化科学家的信息',
    schema: scientistSchema,
  }
);

// ==================== 执行手动拼接 ====================

console.log("=".repeat(60));
console.log("手动拼接 chunk 演示");
console.log("=".repeat(60));

try {
  console.log("\n🤔 正在调用大模型（手动拼接模式）...\n");

  const modelWithTools = model.bindTools([extractScientist]);
  const stream = await modelWithTools.stream(
    "请介绍一下霍金的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  // 手动维护拼接状态
  let fullContent = "";
  let toolCallsBuffer = {}; // { index: { name, args } }
  let chunkCount = 0;

  console.log("📦 正在手动拼接 chunk...\n");

  for await (const chunk of stream) {
    chunkCount++;

    // ==================== 拼接 content ====================
    if (chunk.content) {
      fullContent += chunk.content;
      console.log(`Chunk ${chunkCount}: content += "${chunk.content}"`);
    }

    // ==================== 拼接 tool_calls ====================
    /**
     * tool_calls 的拼接是最复杂的部分。
     *
     * 每个 chunk.tool_calls 是一个数组，每个元素包含：
     * - index: 工具调用的索引（通常是 0）
     * - name: 工具名（可能只在第一个 chunk 里出现）
     * - args: 参数对象（分散在多个 chunk 里）
     *
     * 我们需要按 index 分组，然后合并 name 和 args。
     */
    if (chunk.tool_calls && chunk.tool_calls.length > 0) {
      for (const toolCall of chunk.tool_calls) {
        const index = toolCall.index !== undefined ? toolCall.index : 0;

        // 初始化这个 index 的 buffer
        if (!toolCallsBuffer[index]) {
          toolCallsBuffer[index] = {
            name: "",
            args: {},
          };
        }

        // 合并 name（通常只在第一个 chunk 里出现）
        if (toolCall.name) {
          toolCallsBuffer[index].name = toolCall.name;
          console.log(`Chunk ${chunkCount}: tool_calls[${index}].name = "${toolCall.name}"`);
        }

        // 合并 args（深度合并，因为 args 是对象）
        if (toolCall.args) {
          toolCallsBuffer[index].args = {
            ...toolCallsBuffer[index].args,
            ...toolCall.args,
          };

          const argsKeys = Object.keys(toolCall.args);
          console.log(`Chunk ${chunkCount}: tool_calls[${index}].args += ${argsKeys.join(", ")}`);
        }
      }

      // 显示当前拼接进度
      const currentArgs = toolCallsBuffer[0]?.args || {};
      const argsCount = Object.keys(currentArgs).length;
      console.log(`   → 当前已拼接 ${argsCount} 个字段：${Object.keys(currentArgs).join(", ")}`);
    }
  }

  console.log(`\n✅ 共接收 ${chunkCount} 个 chunk，手动拼接完成！\n`);

  // ==================== 输出拼接结果 ====================

  console.log("📤 拼接后的 content:");
  console.log(fullContent || "(空)");

  console.log("\n📤 拼接后的 tool_calls:");
  const finalToolCalls = Object.values(toolCallsBuffer).map((tc, index) => ({
    index,
    name: tc.name,
    args: tc.args,
  }));
  console.log(JSON.stringify(finalToolCalls, null, 2));

  console.log("\n✅ 提取的结构化数据：");
  console.log(finalToolCalls[0].args);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 进阶：实时显示拼接进度 ====================

console.log("\n\n" + "=".repeat(60));
console.log("进阶：实时显示拼接进度（模拟进度条）");
console.log("=".repeat(60));

/**
 * 手动拼接的一个优势是：你可以实时显示拼接进度。
 * 比如显示"已接收 3/5 个字段"，或者"正在接收 major_achievements..."。
 */
try {
  console.log("\n🤔 正在调用大模型（实时进度模式）...\n");

  const modelWithTools = model.bindTools([extractScientist]);
  const stream = await modelWithTools.stream(
    "请介绍一下图灵的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  let toolCallsBuffer = {};
  const expectedFields = ["name", "birth_year", "nationality", "major_achievements", "famous_theory"];

  console.log("📊 拼接进度：\n");

  for await (const chunk of stream) {
    if (chunk.tool_calls && chunk.tool_calls.length > 0) {
      for (const toolCall of chunk.tool_calls) {
        const index = toolCall.index !== undefined ? toolCall.index : 0;

        if (!toolCallsBuffer[index]) {
          toolCallsBuffer[index] = { name: "", args: {} };
        }

        if (toolCall.name) {
          toolCallsBuffer[index].name = toolCall.name;
        }

        if (toolCall.args) {
          toolCallsBuffer[index].args = {
            ...toolCallsBuffer[index].args,
            ...toolCall.args,
          };

          // 实时显示进度
          const currentArgs = toolCallsBuffer[index].args;
          const receivedFields = Object.keys(currentArgs);
          const progress = Math.round((receivedFields.length / expectedFields.length) * 100);

          // 清除上一行（ANSI 转义码）
          process.stdout.write("\r\x1b[K");
          process.stdout.write(`   进度: ${progress}% (${receivedFields.length}/${expectedFields.length} 字段) - 最新: ${receivedFields[receivedFields.length - 1]}`);
        }
      }
    }
  }

  console.log("\n\n✅ 拼接完成！\n");

  const result = toolCallsBuffer[0].args;
  console.log("📦 最终数据：");
  console.log(result);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 总结 ====================

console.log("\n\n" + "=".repeat(60));
console.log("总结");
console.log("=".repeat(60));
console.log(`
💡 手动拼接 chunk 的关键点：
   1. content: 直接字符串拼接
   2. tool_calls: 按 index 分组，深度合并 args
   3. 可以实时显示拼接进度

✅ 手动拼接的优势：
   - 完全控制拼接逻辑
   - 可以实时显示进度（"已接收 3/5 个字段"）
   - 可以在拼接过程中做额外处理（过滤、转换）
   - 可以提前使用部分数据（比如先显示 name，再显示其他字段）

❌ 手动拼接的劣势：
   - 代码复杂，容易出错
   - 需要自己处理各种边界情况
   - 大部分时候用 concat() 就够了

📌 老王的建议：
   - 默认用 concat()，简单可靠
   - 只有在需要完全控制拼接逻辑时，才手动拼接
   - 如果只是想显示进度，可以用 concat() + 计数器（更简单）

🎯 四种流式场景总结：
   1. stream-basic.mjs — 普通对话，打字机效果（最常用）
   2. stream-tool-calls.mjs — 工具调用，用 concat() 拼接（推荐）
   3. stream-structured.mjs — 结构化输出，用 concat() 拼接（少用）
   4. stream-manual.mjs — 手动拼接，完全控制（高级场景）

💡 最终建议：
   - 聊天界面 → stream-basic.mjs
   - 工具调用 → 直接用 invoke，别用 stream
   - 结构化输出 → 直接用 invoke，别用 stream
   - 别把简单问题复杂化！
`);
