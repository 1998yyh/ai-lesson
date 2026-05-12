import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { StructuredOutputParser } from '@langchain/core/output_parsers';
import { z } from 'zod';

/**
 * ============================================================
 * StructuredOutputParser + 复杂嵌套 Zod Schema
 * ============================================================
 *
 * 这个示例演示如何用 Zod 定义一个**嵌套结构**的 schema，
 * 让模型返回复杂的结构化数据（包含嵌套对象、可选字段、数组等）。
 *
 * 跟 output-parser.mjs 方式二的区别：
 * - schema 更复杂：有嵌套对象（awards、famous_theories、education）
 * - 有可选字段（optional）：模型可以不返回这些字段
 * - 展示了更完整的格式化输出
 *
 * 适合场景：需要从大模型提取结构化的知识图谱、人物档案等复杂数据。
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

// ==================== 定义复杂嵌套 Schema ====================

/**
 * 用 Zod 定义一个科学家的完整档案结构。
 * 注意：
 * - .describe() 里的描述会被注入到 prompt 中，帮助模型理解每个字段的含义
 * - .optional() 表示该字段可以不返回（比如还在世的科学家没有 death_year）
 * - 嵌套的 z.object() 可以定义子结构（如奖项、理论）
 */
const scientistSchema = z.object({
  name: z.string().describe("科学家的全名"),
  birth_year: z.number().describe("出生年份"),
  death_year: z.number().optional().describe("去世年份，如果还在世则不填"),
  nationality: z.string().describe("国籍"),
  fields: z.array(z.string()).describe("研究领域列表"),
  awards: z.array(
    z.object({
      name: z.string().describe("奖项名称"),
      year: z.number().describe("获奖年份"),
      reason: z.string().optional().describe("获奖原因"),
    })
  ).describe("获得的重要奖项列表"),
  major_achievements: z.array(z.string()).describe("主要成就列表"),
  famous_theories: z.array(
    z.object({
      name: z.string().describe("理论名称"),
      year: z.number().optional().describe("提出年份"),
      description: z.string().describe("理论简要描述"),
    })
  ).describe("著名理论列表"),
  education: z.object({
    university: z.string().describe("主要毕业院校"),
    degree: z.string().describe("学位"),
    graduation_year: z.number().optional().describe("毕业年份"),
  }).optional().describe("教育背景"),
  biography: z.string().describe("简短传记，100字以内"),
});

// ==================== 创建 Parser 并调用 ====================

const parser = StructuredOutputParser.fromZodSchema(scientistSchema);

/**
 * 这里没有用 LCEL chain，而是手动拼 prompt + 手动调 parser.parse()。
 * 两种写法都行：
 * - LCEL chain（prompt.pipe(model).pipe(parser)）：更优雅，适合生产环境
 * - 手动调用：更直观，适合教学演示中间过程
 */
const question = `请介绍一下居里夫人（Marie Curie）的详细信息，包括她的教育背景、研究领域、获得的奖项、主要成就和著名理论。

${parser.getFormatInstructions()}`;

console.log('📋 生成的提示词:\n');
console.log(question);

try {
  console.log("\n🤔 正在调用大模型（使用复杂嵌套 Zod Schema）...\n");

  const response = await model.invoke(question);

  console.log("📤 模型原始响应:\n");
  console.log(response.content);

  // parser.parse() 会同时做 JSON 解析 + Zod schema 校验
  const result = await parser.parse(response.content);

  console.log("\n✅ StructuredOutputParser 自动解析并验证的结果:\n");
  console.log(JSON.stringify(result, null, 2));

  // ==================== 格式化展示 ====================
  console.log("\n📊 格式化展示:\n");
  console.log(`👤 姓名: ${result.name}`);
  console.log(`📅 出生年份: ${result.birth_year}`);
  if (result.death_year) {
    console.log(`⚰️  去世年份: ${result.death_year}`);
  }
  console.log(`🌍 国籍: ${result.nationality}`);
  console.log(`🔬 研究领域: ${result.fields.join(', ')}`);

  console.log(`\n🎓 教育背景:`);
  if (result.education) {
    console.log(`   院校: ${result.education.university}`);
    console.log(`   学位: ${result.education.degree}`);
    if (result.education.graduation_year) {
      console.log(`   毕业年份: ${result.education.graduation_year}`);
    }
  }

  console.log(`\n🏆 获得的奖项 (${result.awards.length}个):`);
  result.awards.forEach((award, index) => {
    console.log(`   ${index + 1}. ${award.name} (${award.year})`);
    if (award.reason) {
      console.log(`      原因: ${award.reason}`);
    }
  });

  console.log(`\n💡 著名理论 (${result.famous_theories.length}个):`);
  result.famous_theories.forEach((theory, index) => {
    console.log(`   ${index + 1}. ${theory.name}${theory.year ? ` (${theory.year})` : ''}`);
    console.log(`      ${theory.description}`);
  });

  console.log(`\n🌟 主要成就 (${result.major_achievements.length}个):`);
  result.major_achievements.forEach((achievement, index) => {
    console.log(`   ${index + 1}. ${achievement}`);
  });

  console.log(`\n📖 传记:`);
  console.log(`   ${result.biography}`);

} catch (error) {
  console.error("❌ 错误:", error.message);
  if (error.name === 'ZodError') {
    console.error("验证错误详情:", error.errors);
  }
}
