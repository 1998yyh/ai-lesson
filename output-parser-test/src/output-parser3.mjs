import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';

/**
 * ============================================================
 * 用 Tool（Function Calling）实现结构化输出
 * ============================================================
 *
 * 前面两个文件（output-parser.mjs、output-parser2.mjs）用的是 OutputParser，
 * 本质是在 prompt 里"求"模型返回 JSON，然后解析文本。
 * 这种方式有个致命问题：模型不一定听话，可能返回格式不对的内容。
 *
 * 本文件演示另一种更靠谱的思路——利用 Tool（Function Calling）机制：
 * 模型不是在 content 里吐文本 JSON，而是通过原生的 tool_calls 返回结构化数据。
 * 这是模型底层支持的能力，格式可靠性远高于"文本里塞 JSON"。
 *
 * 核心区别：
 * ┌──────────────────────────────────────────────────────┐
 * │  OutputParser:  模型返回文本 → 你来解析 JSON          │
 * │  Tool 方式:     模型返回 tool_calls → 天然就是结构化的 │
 * └──────────────────────────────────────────────────────┘
 *
 * 本文件演示三种方式：
 * - 方式一：手动定义"假工具" + bindTools，从 tool_calls 里提取数据
 * - 方式二：withStructuredOutput（LangChain 封装，最简洁）
 * - 方式三：withStructuredOutput + 自定义 method（对比 function_calling 和 json_mode）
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

// ==================== 公共 Schema ====================

/**
 * 三种方式共用同一个 Zod schema，方便对比输出结果。
 * 用 .describe() 给每个字段加说明，模型会根据这些说明来填充数据。
 */
const scientistSchema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
  nationality: z.array(z.string()).describe("国籍列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表，至少3项"),
  famous_theory: z.string().describe("最著名的理论"),
});

// ==================== 方式一：手动 bindTools ====================

console.log("=".repeat(60));
console.log("方式一：手动定义 Tool + bindTools");
console.log("=".repeat(60));

/**
 * 这里的 trick 是：定义一个"假工具"，我们根本不打算执行它，
 * 只是借用 Function Calling 机制让模型以结构化的方式返回数据。
 *
 * 为什么这招能用？
 * 因为当你用 bindTools 绑定工具后，模型会通过 tool_calls 返回调用参数，
 * 而这些参数天然就是结构化的 JSON 对象——不需要你手动解析文本。
 *
 * 流程：
 * 1. 定义工具（schema 就是你想要的数据结构）
 * 2. model.bindTools([工具])
 * 3. 调用模型，模型返回 tool_calls
 * 4. 从 tool_calls[0].args 里拿数据——已经是 JS 对象了
 */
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

try {
  console.log("\n🤔 正在调用大模型（bindTools 方式）...\n");

  // 绑定工具，模型就知道可以通过 tool_calls 返回数据
  const modelWithTools = model.bindTools([extractScientist]);

  const response = await modelWithTools.invoke(
    "请介绍一下爱因斯坦的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  /**
   * 关键：数据在 response.tool_calls 里，不在 response.content 里！
   *
   * response.content 可能是空字符串（模型认为不需要文本回复），
   * 而 response.tool_calls 是一个数组，每个元素包含：
   * - name: 工具名（'extract_scientist_info'）
   * - args: 调用参数（就是我们要的结构化数据）
   */
  console.log("📤 response.content（可能为空）:");
  console.log(response.content || "(空)");

  console.log("\n📤 response.tool_calls（结构化数据在这里）:");
  console.log(JSON.stringify(response.tool_calls, null, 2));

  // 直接从 args 里拿，不需要 JSON.parse，因为已经是对象了
  const result = response.tool_calls[0].args;

  console.log("\n✅ 提取成功！直接就是 JS 对象：");
  console.log(result);
  console.log(`\n📌 快速访问：姓名 = ${result.name}，出生年份 = ${result.birth_year}`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 方式二：withStructuredOutput（推荐） ====================

console.log("\n\n" + "=".repeat(60));
console.log("方式二：withStructuredOutput（最简洁，推荐）");
console.log("=".repeat(60));

/**
 * withStructuredOutput 是 LangChain 对 Tool 方式的高级封装。
 * 它底层做的事情跟方式一一样（定义假工具 → bindTools → 提取 args），
 * 但帮你把所有样板代码都封装好了，一行搞定。
 *
 * 你只需要传入 Zod schema，它返回一个新的"结构化模型"，
 * 调用这个模型的 invoke() 直接就返回符合 schema 的 JS 对象。
 *
 * 对比：
 * - 方式一：定义工具 → bindTools → invoke → 从 tool_calls[0].args 提取
 * - 方式二：withStructuredOutput(schema) → invoke → 直接拿到对象
 */
try {
  console.log("\n🤔 正在调用大模型（withStructuredOutput 方式）...\n");

  const structuredModel = model.withStructuredOutput(scientistSchema);

  // invoke 直接返回符合 schema 的 JS 对象，不需要中间步骤
  const result = await structuredModel.invoke(
    "请介绍一下牛顿的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  console.log("✅ 一步到位！直接就是结构化对象：\n");
  console.log(result);
  console.log(`\n📌 类型安全：birth_year 是 number → ${typeof result.birth_year}`);
  console.log(`📌 数组字段：nationality → ${JSON.stringify(result.nationality)}`);
  console.log(`📌 数组字段：major_achievements (${result.major_achievements.length}项)`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 方式三：withStructuredOutput + includeRaw ====================

console.log("\n\n" + "=".repeat(60));
console.log("方式三：withStructuredOutput + includeRaw（调试利器）");
console.log("=".repeat(60));

/**
 * 有时候你想看模型的原始响应（比如调试的时候），
 * 可以传 includeRaw: true，返回值会变成 { raw, parsed } 的结构：
 * - raw: 模型的原始 AIMessage（包含 tool_calls、content 等全部信息）
 * - parsed: 解析后的结构化对象（跟方式二一样）
 *
 * 这在调试"为什么解析失败"的时候非常有用——
 * 你可以看到模型到底返回了什么原始数据。
 */
try {
  console.log("\n🤔 正在调用大模型（includeRaw 模式）...\n");

  const structuredModelWithRaw = model.withStructuredOutput(scientistSchema, {
    includeRaw: true,
  });

  const response = await structuredModelWithRaw.invoke(
    "请介绍一下居里夫人的信息，包含姓名、出生年份、国籍、主要成就和著名理论。"
  );

  // response.raw 是完整的 AIMessage
  console.log("📤 原始响应 (raw) 的 tool_calls:");
  console.log(JSON.stringify(response.raw.tool_calls, null, 2));

  // response.parsed 是解析后的对象
  console.log("\n✅ 解析后的结构化数据 (parsed):");
  console.log(response.parsed);

  console.log(`\n📌 两者是同一份数据，parsed 就是从 raw.tool_calls[0].args 提取的`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 三种方式总结 ====================

console.log("\n\n" + "=".repeat(60));
console.log("总结：结构化输出的四种方式对比");
console.log("=".repeat(60));
console.log(`
┌────────────────────────────┬────────────────────────────────┬──────────┐
│ 方式                       │ 原理                           │ 推荐度   │
├────────────────────────────┼────────────────────────────────┼──────────┤
│ 1. prompt 里要求返回 JSON  │ 文本输出 → 手动 JSON.parse     │ ⭐       │
│    (normal.mjs)            │ 最不可靠，模型可能不听话       │          │
├────────────────────────────┼────────────────────────────────┼──────────┤
│ 2. OutputParser            │ 文本输出 → Parser 自动解析     │ ⭐⭐     │
│    (output-parser.mjs)     │ 比手动好，但本质还是解析文本   │          │
├────────────────────────────┼────────────────────────────────┼──────────┤
│ 3. bindTools (手动)        │ 模型通过 tool_calls 返回       │ ⭐⭐⭐   │
│    (本文件 方式一)          │ 原生结构化，可靠性高           │          │
├────────────────────────────┼────────────────────────────────┼──────────┤
│ 4. withStructuredOutput    │ 封装了 bindTools + 提取        │ ⭐⭐⭐⭐ │
│    (本文件 方式二)          │ 最简洁，一行搞定，强烈推荐     │          │
└────────────────────────────┴────────────────────────────────┴──────────┘
`);
