import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { z } from 'zod';
import { concat } from '@langchain/core/utils/stream';

/**
 * ============================================================
 * 场景三：流式 + withStructuredOutput
 * ============================================================
 *
 * withStructuredOutput 也支持流式！
 *
 * 但注意：返回的 chunk 不是最终的结构化对象，而是 AIMessageChunk。
 * 你需要自己拼接所有 chunk，然后从 tool_calls 里提取数据。
 *
 * 说白了，withStructuredOutput 的流式版本跟 stream-tool-calls.mjs 差不多，
 * 只是它帮你封装了 bindTools 的步骤，代码稍微简洁一点。
 *
 * 核心流程：
 * 1. model.withStructuredOutput(schema) 创建结构化模型
 * 2. structuredModel.stream() 获取流式迭代器
 * 3. 用 concat() 拼接所有 chunk
 * 4. 从最终的 tool_calls 里提取数据
 *
 * 老王的吐槽：
 * 结构化输出 + 流式，这组合有点鸡肋。
 * 因为结构化数据要等全部完成才能用（你不能用半个 JSON 对象），
 * 所以流式的"实时反馈"优势在这里体现不出来。
 * 除非你想显示"正在生成结构化数据..."的进度提示，否则直接用 invoke 更简单。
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

// ==================== 定义 Schema ====================

const scientistSchema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
  nationality: z.array(z.string()).describe("国籍列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表，至少3项"),
  famous_theory: z.string().describe("最著名的理论"),
});

// ==================== 执行流式 + withStructuredOutput ====================

console.log("=".repeat(60));
console.log("流式 + withStructuredOutput 演示");
console.log("=".repeat(60));

try {
  console.log("\n🤔 正在调用大模型（流式 + withStructuredOutput）...\n");

  // 创建结构化模型
  const structuredModel = model.withStructuredOutput(scientistSchema);

  const stream = await structuredModel.stream(
    "请介绍一下居里夫人的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  let finalMessage = null;
  let chunkCount = 0;

  console.log("📦 正在接收 chunk...\n");

  for await (const chunk of stream) {
    chunkCount++;

    // 打印进度（模拟实时反馈）
    console.log(`Chunk ${chunkCount} 到达 (${JSON.stringify(chunk).length} 字节)`);

    // 拼接 chunk
    if (finalMessage === null) {
      finalMessage = chunk;
    } else {
      finalMessage = concat(finalMessage, chunk);
    }
  }

  console.log(`\n✅ 共接收 ${chunkCount} 个 chunk，拼接完成！\n`);

  /**
   * 注意：finalMessage 可能是两种形式之一：
   * 1. 如果模型用的是 tool_calls 模式，finalMessage 是 AIMessage，数据在 tool_calls[0].args
   * 2. 如果模型用的是 json_mode，finalMessage 可能直接就是结构化对象
   *
   * 通义千问默认用 tool_calls 模式，所以我们从 tool_calls 里提取。
   */
  let result;
  if (finalMessage.tool_calls && finalMessage.tool_calls.length > 0) {
    result = finalMessage.tool_calls[0].args;
    console.log("📤 数据来源：tool_calls[0].args");
  } else {
    result = finalMessage;
    console.log("📤 数据来源：直接返回的对象");
  }

  console.log("\n✅ 最终结构化数据：");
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
 * 看看用 invoke 有多简单——一行搞定，直接拿到结构化对象。
 */
try {
  console.log("\n🤔 正在调用大模型（invoke 方式）...\n");

  const structuredModel = model.withStructuredOutput(scientistSchema);

  const result = await structuredModel.invoke(
    "请介绍一下霍金的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  console.log("✅ 一步到位！直接拿到结构化对象：");
  console.log(result);

  console.log("\n💡 对比总结：");
  console.log("   - stream: 需要 concat() 拼接，代码复杂，但可以显示进度");
  console.log("   - invoke: 一行搞定，简单直接");
  console.log("   - 结论: 大部分场景用 invoke，除非你真的需要显示进度");

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 进阶：includeRaw 模式 ====================

console.log("\n\n" + "=".repeat(60));
console.log("进阶：includeRaw 模式（调试利器）");
console.log("=".repeat(60));

/**
 * includeRaw: true 会返回 { raw, parsed } 结构：
 * - raw: 模型的原始 AIMessage
 * - parsed: 解析后的结构化对象
 *
 * 在流式场景下，你需要拼接所有 chunk，最后从 raw 和 parsed 里提取数据。
 * 这在调试"为什么解析失败"的时候很有用。
 */
try {
  console.log("\n🤔 正在调用大模型（includeRaw + 流式）...\n");

  const structuredModelWithRaw = model.withStructuredOutput(scientistSchema, {
    includeRaw: true,
  });

  const stream = await structuredModelWithRaw.stream(
    "请介绍一下图灵的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  let finalMessage = null;
  let chunkCount = 0;

  for await (const chunk of stream) {
    chunkCount++;
    if (finalMessage === null) {
      finalMessage = chunk;
    } else {
      finalMessage = concat(finalMessage, chunk);
    }
  }

  console.log(`✅ 共接收 ${chunkCount} 个 chunk，拼接完成！\n`);

  // includeRaw 模式下，finalMessage 是 { raw, parsed } 结构
  console.log("📤 原始响应 (raw) 的 tool_calls:");
  console.log(JSON.stringify(finalMessage.raw?.tool_calls, null, 2));

  console.log("\n✅ 解析后的结构化数据 (parsed):");
  console.log(finalMessage.parsed);

  console.log("\n💡 includeRaw 的用途：");
  console.log("   - 调试：看模型到底返回了什么原始数据");
  console.log("   - 对比：raw 和 parsed 是否一致");
  console.log("   - 排查：解析失败时，从 raw 里找原因");

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 总结 ====================

console.log("\n\n" + "=".repeat(60));
console.log("总结");
console.log("=".repeat(60));
console.log(`
💡 流式 + withStructuredOutput 的关键点：
   1. 返回的是 AIMessageChunk，需要 concat() 拼接
   2. 拼接完成后，从 tool_calls 或直接对象里提取数据
   3. includeRaw: true 可以看到原始响应（调试用）

❌ 老王的吐槽：
   - 结构化输出 + 流式，这组合有点鸡肋
   - 因为结构化数据要等全部完成才能用（你不能用半个 JSON 对象）
   - 流式的"实时反馈"优势在这里体现不出来

✅ 什么时候用流式 + withStructuredOutput：
   - 需要显示"正在生成结构化数据..."的进度提示
   - 需要在生成过程中做其他事情（比如显示加载动画）
   - 但大部分时候，直接用 invoke 更简单

📌 推荐做法：
   - 结构化输出 → 用 invoke
   - 聊天界面 → 用 stream（基础流式输出）
   - 工具调用 → 用 invoke
   - 别把简单问题复杂化！
`);
