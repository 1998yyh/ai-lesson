// ============================================================
// Runnable 示例：结构化输出解析
// ============================================================
// 这个文件演示 LangChain 里一个非常常见的学习场景：
// 让模型不只是“随便回答一段话”，而是按照我们定义好的 JSON 结构返回。
// 对初学者来说，这一步很关键，因为真实业务里经常需要把 LLM 输出继续交给程序处理，
// 如果输出格式不稳定，后面的代码就会像憨批一样到处报错。

import 'dotenv/config';

import { StructuredOutputParser } from '@langchain/core/output_parsers';
import { PromptTemplate } from '@langchain/core/prompts';
import { ChatOpenAI } from '@langchain/openai';
import { z } from 'zod';

// --- 模型初始化 ---
// ChatOpenAI 这里并不一定只调用 OpenAI 官方服务。
// 本项目使用 DashScope 的 OpenAI 兼容接口，所以只要配置 baseURL 和 apiKey，
// LangChain 就能用统一的 OpenAI 调用方式访问通义千问模型。
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// --- 定义输出结构 schema ---
// zod 用来描述“模型最终必须返回什么结构”。
// 这里要求模型返回两个字段：
// 1. translation：翻译后的英文文本
// 2. keywords：长度必须为 3 的关键词数组
// 这样后续业务代码就可以稳定读取 result.translation 和 result.keywords，
// 不用再从一大段自然语言里抠字符串，少造孽。
const schema = z.object({
  translation: z.string().describe('翻译后的英文文本'),
  keywords: z.array(z.string()).length(3).describe('3 个关键词'),
});

// StructuredOutputParser 会根据 zod schema 生成两样东西：
// 1. format instructions：告诉模型应该输出什么格式
// 2. parser：把模型返回内容解析成普通 JavaScript 对象
const outputParser = StructuredOutputParser.fromZodSchema(schema);

// --- 构造 Prompt 模板 ---
// {format_instructions} 是结构化输出的关键。
// 如果只让模型“翻译并总结关键词”，模型可能返回 Markdown、编号列表或闲聊文本；
// 把 parser 生成的格式要求塞进 Prompt，模型才更可能返回可解析的 JSON。
const promptTemplate = PromptTemplate.fromTemplate(
  '将以下文本翻译成英文，然后总结为 3 个关键词。\n\n文本：{text}\n\n{format_instructions}',
);

const input = {
  text: 'LangChain 是一个强大的 AI 应用开发框架',
  format_instructions: outputParser.getFormatInstructions(),
};

// --- 调用链路：Prompt → 模型 → 解析器 ---
// 这里故意拆成三步写，方便学习者看清楚每一步的输入输出：
// 1. format：把模板和变量合成最终 Prompt
// 2. invoke：把 Prompt 发给模型，得到 AIMessage
// 3. parse：把 AIMessage 解析成符合 schema 的 JS 对象
const formattedPrompt = await promptTemplate.format(input);
const response = await model.invoke(formattedPrompt);
const result = await outputParser.invoke(response);

console.log('最终结果:');
console.log(result);
