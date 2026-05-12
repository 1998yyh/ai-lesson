import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { JsonOutputParser } from '@langchain/core/output_parsers';
import { ChatPromptTemplate } from '@langchain/core/prompts';

/**
 * ============================================================
 * 使用 LangChain 内置的 JsonOutputParser
 * ============================================================
 *
 * LangChain 提供了 @langchain/core/output_parsers 模块，里面有现成的
 * OutputParser 可以直接用，不需要自己手写正则去清洗。
 *
 * 常用的 OutputParser：
 * - StringOutputParser：最简单，把 AIMessage 的 content 提取为字符串
 * - JsonOutputParser：专门处理 JSON 输出，自动处理 markdown 代码块包裹
 * - StructuredOutputParser：基于 Zod schema 做结构化解析+校验
 *
 * 本文件演示 JsonOutputParser 的用法，它能自动处理通义千问返回的
 * ```json ... ``` 格式，不需要你手动去剥离代码块标记。
 *
 * 关键概念——LCEL (LangChain Expression Language) 链式调用：
 *   prompt | model | parser
 * 这个管道的意思是：先用 prompt 模板格式化输入 → 传给 model 推理 →
 * 把模型输出传给 parser 解析。整个过程一气呵成。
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

// ==================== 方式一：JsonOutputParser 基础用法 ====================

console.log("=" .repeat(60));
console.log("方式一：JsonOutputParser 基础用法");
console.log("=".repeat(60));

/**
 * JsonOutputParser 会自动：
 * 1. 从 AIMessage 中提取 content
 * 2. 去除 markdown 代码块包裹（```json ... ```）
 * 3. JSON.parse 解析成对象
 *
 * 你不需要关心模型是返回纯 JSON 还是代码块包裹的 JSON，它都能处理。
 */
const jsonParser = new JsonOutputParser();

/**
 * getFormatInstructions() 会返回一段提示词，告诉模型应该如何格式化输出。
 * 你可以把它塞到 prompt 里，让模型更可能返回规范的 JSON。
 * 虽然通义千问不一定完全遵守，但有总比没有好。
 */
console.log("\n📝 Parser 的格式化指令（会注入到 prompt 中）：");
console.log(jsonParser.getFormatInstructions());

// 用 ChatPromptTemplate 构建提示词，把格式化指令也塞进去
const prompt = ChatPromptTemplate.fromMessages([
  ["system", "你是一个有用的助手。请严格按照要求的格式返回数据。\n{format_instructions}"],
  ["human", "{query}"],
]);

/**
 * LCEL 链式调用：prompt | model | parser
 * 这是 LangChain 的核心设计模式——把多个组件像管道一样串起来。
 *
 * 执行流程：
 * 1. prompt.format({ query, format_instructions }) → 生成完整的消息数组
 * 2. model.invoke(messages) → 大模型推理，返回 AIMessage
 * 3. jsonParser.parse(aiMessage.content) → 解析 JSON，返回 JS 对象
 */
const chain = prompt.pipe(model).pipe(jsonParser);

try {
  console.log("\n🤔 正在调用大模型（通过 LCEL chain）...\n");

  const result = await chain.invoke({
    query: "请介绍一下爱因斯坦的信息，包含以下字段：name（姓名）、birth_year（出生年份）、nationality（国籍，数组）、major_achievements（主要成就，数组）、famous_theory（著名理论）。",
    format_instructions: jsonParser.getFormatInstructions(),
  });

  // result 已经是解析好的 JS 对象了，不需要再 JSON.parse！
  console.log("✅ 解析成功！直接就是 JS 对象：\n");
  console.log(result);
  console.log(`\n📌 快速访问：姓名 = ${result.name}，出生年份 = ${result.birth_year}`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}

// ==================== 方式二：带 Zod Schema 校验的 StructuredOutputParser ====================

console.log("\n\n" + "=".repeat(60));
console.log("方式二：StructuredOutputParser + Zod Schema 校验");
console.log("=".repeat(60));

import { StructuredOutputParser } from '@langchain/core/output_parsers';
import { z } from 'zod';

/**
 * StructuredOutputParser 比 JsonOutputParser 更强大：
 * - 你可以用 Zod 定义期望的数据结构（schema）
 * - 解析后会自动校验数据是否符合 schema
 * - 如果字段缺失或类型错误，会抛出明确的错误信息
 *
 * 这在生产环境中非常有用——你不能信任大模型一定返回正确结构的数据，
 * 必须有校验机制兜底。
 */
const scientistSchema = z.object({
  name: z.string().describe("科学家姓名"),
  birth_year: z.number().describe("出生年份"),
  nationality: z.array(z.string()).describe("国籍列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表"),
  famous_theory: z.string().describe("最著名的理论"),
});

// 从 Zod schema 创建 StructuredOutputParser
const structuredParser = StructuredOutputParser.fromZodSchema(scientistSchema);

console.log("\n📝 StructuredOutputParser 的格式化指令（更详细，包含字段说明）：");
console.log(structuredParser.getFormatInstructions());

const prompt2 = ChatPromptTemplate.fromMessages([
  ["system", "你是一个有用的助手。\n{format_instructions}"],
  ["human", "{query}"],
]);

const chain2 = prompt2.pipe(model).pipe(structuredParser);

try {
  console.log("\n🤔 正在调用大模型（带 Schema 校验）...\n");

  const result = await chain2.invoke({
    query: "请介绍一下牛顿的信息。",
    format_instructions: structuredParser.getFormatInstructions(),
  });

  console.log("✅ 解析+校验成功！数据结构完全符合 Schema：\n");
  console.log(result);
  console.log(`\n📌 类型安全：birth_year 是 number 类型 → ${typeof result.birth_year}`);
  console.log(`📌 数组校验：nationality 是数组 → ${Array.isArray(result.nationality)}`);

} catch (error) {
  console.error("❌ 错误:", error.message);
}
