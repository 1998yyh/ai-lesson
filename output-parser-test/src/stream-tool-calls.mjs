import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { concat } from '@langchain/core/utils/stream';

/**
 * ============================================================
 * 场景二：流式 + Tool Calls（工具调用场景）
 * ============================================================
 *
 * 这是最复杂的流式场景：模型返回 tool_calls，但数据分散在多个 chunk 里。
 *
 * 问题：
 * - chunk[0] 可能只有 tool_calls[0].name
 * - chunk[1] 可能有 tool_calls[0].args 的一部分
 * - chunk[2] 继续补充 args...
 * - 你需要等所有 chunk 都到了，才能拿到完整的 args
 *
 * 解决方案：
 * 1. 用 concat() 工具函数累积拼接所有 chunk
 * 2. 最终得到完整的 AIMessage（跟 invoke 返回的一样）
 * 3. 从 tool_calls[0].args 提取数据
 *
 * 关键函数：concat(message1, message2)
 * - 来自 @langchain/core/utils/stream
 * - 专门用来拼接 MessageChunk
 * - 会智能合并 content、tool_calls、additional_kwargs 等字段
 *
 * 老王的建议：
 * 如果你是做 Agent 工具调用循环，直接用 invoke 就行了！
 * 流式场景下拼接 tool_calls 很麻烦，而且你反正要等完整数据才能执行工具。
 * stream 主要用在面向用户的聊天界面，工具调用场景用 invoke 更简单。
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

/**
 * 定义一个"假工具"，用来让模型以结构化方式返回数据。
 * 这个工具不会真的被执行，只是借用 Function Calling 机制。
 */
const scientistSchema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
  nationality: z.array(z.string()).describe("国籍列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表，至少3项"),
  famous_theory: z.string().describe("最著名的理论"),
});

const extractScientist = tool(
  async (input) => {
    // 这个函数永远不会被执行，写个占位就行
    return JSON.stringify(input);
  },
  {
    name: 'extract_scientist_info',
    description: '提取并结构化科学家的信息',
    schema: scientistSchema,
  }
);

// ==================== 执行流式 + Tool Calls ====================

console.log("=".repeat(60));
console.log("流式 + Tool Calls 演示");
console.log("=".repeat(60));

try {
  console.log("\n🤔 正在调用大模型（流式 + bindTools）...\n");

  // 绑定工具，模型就知道可以通过 tool_calls 返回数据
  const modelWithTools = model.bindTools([extractScientist]);

  const stream = await modelWithTools.stream(
    "请介绍一下牛顿的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  /**
   * 关键：用 concat() 累积拼接所有 chunk
   *
   * 为什么不能直接用 chunk.tool_calls？
   * 因为 tool_calls 的数据分散在多个 chunk 里：
   * - chunk[0]: { tool_calls: [{ name: "extract_scientist_info" }] }
   * - chunk[1]: { tool_calls: [{ args: { name: "牛顿" } }] }
   * - chunk[2]: { tool_calls: [{ args: { birth_year: 1643 } }] }
   * - ...
   *
   * concat() 会把这些碎片拼成完整的 tool_calls。
   */
  let finalMessage = null;
  let chunkCount = 0;

  console.log("📦 正在接收 chunk...\n");

  for await (const chunk of stream) {
    chunkCount++;

    // 打印每个 chunk 的内容（调试用）
    console.log(`Chunk ${chunkCount}:`, {
      content: chunk.content || "(空)",
      tool_calls: chunk.tool_calls?.length > 0 ? `有数据 (${JSON.stringify(chunk.tool_calls).length} 字节)` : "无",
    });

    // 累积拼接
    if (finalMessage === null) {
      finalMessage = chunk;
    } else {
      finalMessage = concat(finalMessage, chunk);
    }
  }

  console.log(`\n✅ 共接收 ${chunkCount} 个 chunk，拼接完成！\n`);

  // 现在 finalMessage 就是完整的 AIMessage，跟 invoke 返回的一样
  console.log("📤 完整的 tool_calls:");
  console.log(JSON.stringify(finalMessage.tool_calls, null, 2));

  // 直接从 args 里拿，不需要 JSON.parse，因为已经是对象了
  const result = finalMessage.tool_calls[0].args;

  console.log("\n✅ 提取成功！结构化数据：");
  console.log(result);
  console.log(`\n📌 快速访问：姓名 = ${result.name}，出生年份 = ${result.birth_year}`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 对比 invoke 方式 ====================

console.log("\n\n" + "=".repeat(60));
console.log("对比：用 invoke 实现同样功能");
console.log("=".repeat(60));

/**
 * 看看用 invoke 有多简单——一行搞定，不需要拼接。
 * 这就是为什么老王说 Agent 工具调用循环用 invoke 就够了。
 */
try {
  console.log("\n🤔 正在调用大模型（invoke 方式）...\n");

  const modelWithTools = model.bindTools([extractScientist]);

  const response = await modelWithTools.invoke(
    "请介绍一下爱因斯坦的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  const result = response.tool_calls[0].args;

  console.log("✅ 一步到位！直接拿到完整数据：");
  console.log(result);

  console.log("\n💡 对比总结：");
  console.log("   - stream: 需要 concat() 拼接，代码复杂");
  console.log("   - invoke: 一行搞定，简单直接");
  console.log("   - 结论: 工具调用场景用 invoke，别给自己找麻烦");

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 总结 ====================

console.log("\n\n" + "=".repeat(60));
console.log("总结");
console.log("=".repeat(60));
console.log(`
💡 流式 + Tool Calls 的关键点：
   1. tool_calls 数据分散在多个 chunk 里
   2. 必须用 concat() 拼接所有 chunk
   3. 拼接完成后，跟 invoke 返回的一样

❌ 老王的建议：
   - Agent 工具调用循环 → 用 invoke，别用 stream
   - 原因：你反正要等完整数据才能执行工具，流式没意义
   - stream 主要用在面向用户的聊天界面

✅ 什么时候用流式 + Tool Calls：
   - 需要实时显示工具调用进度（比如"正在查询数据库..."）
   - 需要在工具调用完成前做其他事情
   - 但这种场景很少见，大部分时候 invoke 就够了
`);
