import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';

/**
 * ============================================================
 * 场景一：基础流式输出（打字机效果）
 * ============================================================
 *
 * 这是最简单的流式场景：普通对话，模型一边生成一边往外吐。
 *
 * invoke vs stream 核心区别：
 * ┌──────────────────────────────────────────────────────────┐
 * │ invoke:  等模型全部生成完，一次性返回完整 AIMessage      │
 * │ stream:  模型一边生成一边返回 chunk，打字机效果          │
 * └──────────────────────────────────────────────────────────┘
 *
 * 关键点：
 * - stream() 返回一个异步迭代器（AsyncIterator）
 * - 每个 chunk 是 AIMessageChunk 对象，包含 content 字段
 * - 用 for await...of 逐个处理 chunk
 * - process.stdout.write() 不换行，实现打字机效果
 *
 * 适用场景：
 * - 面向用户的聊天界面
 * - 需要实时反馈的场景
 * - 提升用户体验（不用干等）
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

// ==================== 执行流式输出 ====================

console.log("=".repeat(60));
console.log("基础流式输出演示");
console.log("=".repeat(60));

try {
  console.log("\n🤔 用户提问：介绍一下爱因斯坦\n");
  console.log("🤖 AI 回复（流式）：\n");

  // 调用 stream() 获取异步迭代器
  const stream = await model.stream("用两句话介绍爱因斯坦的主要贡献");

  // 逐 chunk 打印，不换行，实现打字机效果
  for await (const chunk of stream) {
    // chunk.content 是当前这一小段文本
    process.stdout.write(chunk.content);
  }

  console.log("\n\n✅ 流式输出完成！");

  console.log("\n💡 对比 invoke 方式：");
  console.log("   - invoke: 等 3 秒 → 啪，一大段文字出现");
  console.log("   - stream: 文字一个个蹦出来，用户体验好");

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 进阶：收集完整内容 ====================

console.log("\n\n" + "=".repeat(60));
console.log("进阶：流式输出 + 收集完整内容");
console.log("=".repeat(60));

/**
 * 有时候你既想要打字机效果，又想保存完整内容（比如存数据库）。
 * 可以在循环里同时做两件事：打印 + 拼接。
 */
try {
  console.log("\n🤔 用户提问：牛顿的三大定律是什么\n");
  console.log("🤖 AI 回复（流式 + 收集）：\n");

  const stream = await model.stream("用一句话概括牛顿三大定律");

  let fullContent = ""; // 用来收集完整内容

  for await (const chunk of stream) {
    // 1. 实时打印（用户看到打字机效果）
    process.stdout.write(chunk.content);

    // 2. 拼接完整内容（后续可以存数据库）
    fullContent += chunk.content;
  }

  console.log("\n\n✅ 流式输出完成！");
  console.log("\n📦 收集到的完整内容：");
  console.log(fullContent);
  console.log(`\n📏 总长度：${fullContent.length} 个字符`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 总结 ====================

console.log("\n\n" + "=".repeat(60));
console.log("总结");
console.log("=".repeat(60));
console.log(`
💡 基础流式输出的使用场景：
   ✅ 聊天界面（打字机效果）
   ✅ 长文本生成（实时反馈）
   ✅ 提升用户体验（不用干等）

❌ 不适合的场景：
   ❌ Agent 工具调用循环（需要完整数据才能解析 tool_calls）
   ❌ 结构化输出（需要等全部完成才能解析 JSON）
   ❌ 后台任务（没人看，流式没意义）

📌 下一步：
   - stream-tool-calls.mjs — 流式 + 工具调用（复杂场景）
   - stream-structured.mjs — 流式 + 结构化输出
   - stream-manual.mjs — 手动拼接 chunk（完全控制）
`);
