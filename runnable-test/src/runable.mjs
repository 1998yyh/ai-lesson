// ============================================================
// RunnableSequence + 结构化输出示例
// ============================================================
// 这个文件演示 LangChain 里的 RunnableSequence：
// PromptTemplate 负责把用户输入拼成提示词，ChatOpenAI 负责调用通义千问，
// StructuredOutputParser 负责把模型返回内容解析成稳定的 JavaScript 对象。
//
// 对初学者来说，这个例子最重要的点是：不要只让模型“自由发挥”输出文本，
// 而是用 schema 明确告诉模型和解析器：最终结果应该长什么样。

import 'dotenv/config';

import { StructuredOutputParser } from '@langchain/core/output_parsers';
import { PromptTemplate } from '@langchain/core/prompts';
import { RunnableSequence } from '@langchain/core/runnables';
import { ChatOpenAI } from '@langchain/openai';
import { z } from 'zod';

// --- 模型初始化 ---

// ChatOpenAI 这里不是直连 OpenAI，而是通过 DashScope 的 OpenAI 兼容接口
// 调用通义千问。这样写的好处是：LangChain 仍然使用统一的 OpenAI 适配器，
// 但底层模型服务可以替换成阿里云通义千问。
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// --- 定义输出结构 ---

// Zod schema 相当于给模型输出结果立规矩：
// 1. translation 必须是字符串；
// 2. keywords 必须是长度为 3 的字符串数组。
// StructuredOutputParser 会根据这个 schema 生成格式说明，并在模型返回后做解析。
const schema = z.object({
  translation: z.string().describe('翻译后的英文文本'),
  keywords: z.array(z.string()).length(3).describe('3 个关键词'),
});

const outputParser = StructuredOutputParser.fromZodSchema(schema);

// --- 定义提示词模板 ---

// {format_instructions} 是解析器生成的“输出格式说明”。
// 把它塞进提示词后，模型更容易按 JSON 结构返回，后面的 parser 才能稳定解析。
const promptTemplate = PromptTemplate.fromTemplate(
  '将以下文本翻译成英文，然后总结为 3 个关键词。\n\n文本：{text}\n\n{format_instructions}',
);

// --- 组装 Runnable 链 ---

// RunnableSequence 会按数组顺序执行：
// 1. promptTemplate：把输入变量填进提示词；
// 2. model：把提示词发给大模型；
// 3. outputParser：把模型文本解析成结构化对象。
const chain = RunnableSequence.from([
  promptTemplate,
  model,
  outputParser,
]);

// --- 准备输入并运行链 ---

const input = {
  text: 'LangChain 是一个强大的 AI 应用开发框架',
  format_instructions: outputParser.getFormatInstructions(),
};

const result = await chain.invoke(input);

console.log('最终结果:');
console.log(result);
