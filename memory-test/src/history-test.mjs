/**
 * LangChain 对话历史（Chat History）示例
 *
 * 本文件演示 LLM 对话中"记忆"能力的最基础实现方式：InMemoryChatMessageHistory
 *
 * 核心概念：
 *   - LLM 本身是"无状态"的，每次调用都是独立的，它不会记得上一句你说了什么
 *   - 要让 AI 有"记忆"，需要我们手动维护一个消息列表（对话历史）
 *   - 每次调用时，把完整的历史消息一起发给 LLM，它才能理解上下文
 *
 * 本示例的学习重点：
 *   1. InMemoryChatMessageHistory 的基本用法（添加消息、获取历史）
 *   2. SystemMessage / HumanMessage / AIMessage 三种消息类型的组织方式
 *   3. 多轮对话中如何让 AI "记住"之前说过的话
 *
 * 运行方式：node memory-test/src/history-test.mjs
 */

import 'dotenv/config';

// ChatOpenAI: LangChain 封装的 OpenAI 兼容聊天模型客户端
import { ChatOpenAI } from '@langchain/openai';
// InMemoryChatMessageHistory: 基于内存的对话历史存储
// 适合学习和原型验证，生产环境通常用 Redis/数据库 持久化存储
import { InMemoryChatMessageHistory } from "@langchain/core/chat_history";
// HumanMessage: 用户发送的消息
// SystemMessage: 系统提示词，定义 AI 的角色和行为规则
import { HumanMessage, SystemMessage } from "@langchain/core/messages";

// --- 初始化 LLM 模型 ---
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0, // 0 = 回答更稳定确定，适合教学演示
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

async function inMemoryDemo() {
  /**
   * 创建内存对话历史实例
   * 它就像一个数组，按顺序存储所有对话消息
   * 注意：程序退出后数据就丢失了，这就是"内存"存储的特点
   */
  const history = new InMemoryChatMessageHistory();

  // SystemMessage 不放进 history 里，而是每次调用时手动拼在消息列表最前面
  // 因为 system prompt 是固定的"角色设定"，不属于用户和 AI 的对话内容
  const systemMessage = new SystemMessage(
    "你是一个友好、幽默的做菜助手，喜欢分享美食和烹饪技巧。"
  );

  // --- 第一轮对话 ---
  console.log("[第一轮对话]");
  const userMessage1 = new HumanMessage("你今天吃的什么？");
  await history.addMessage(userMessage1);

  // 组装消息列表：system + 所有历史消息
  // 此时历史里只有 userMessage1，所以 LLM 收到的是 [system, human]
  const messages1 = [systemMessage, ...(await history.getMessages())];
  const response1 = await model.invoke(messages1);
  // 把 AI 的回复也存入历史，这样下一轮对话时 AI 就能"记住"自己说过什么
  await history.addMessage(response1);

  console.log(`用户: ${userMessage1.content}`);
  console.log(`助手: ${response1.content}\n`);

  // --- 第二轮对话（验证"记忆"能力）---
  // "好吃吗？"这个问题本身很模糊，只有知道上一轮聊了什么才能正确回答
  // 如果没有历史记录，AI 会困惑"什么好吃？"；有了历史，AI 知道在聊食物
  console.log("[第二轮对话 - 基于历史记录]");
  const userMessage2 = new HumanMessage("好吃吗？");
  await history.addMessage(userMessage2);

  // 此时历史里有：[human1, ai1, human2]，加上 system 一共 4 条消息发给 LLM
  const messages2 = [systemMessage, ...(await history.getMessages())];
  const response2 = await model.invoke(messages2);
  await history.addMessage(response2);

  console.log(`用户: ${userMessage2.content}`);
  console.log(`助手: ${response2.content}\n`);

  // --- 展示完整的历史消息列表 ---
  // 验证 history 确实按顺序保存了所有对话消息
  console.log("[历史消息记录]");
  const allMessages = await history.getMessages();
  console.log(`共保存了 ${allMessages.length} 条消息：`);
  allMessages.forEach((msg, index) => {
    const type = msg.type;
    const prefix = type === 'human' ? '用户' : '助手';
    console.log(`  ${index + 1}. [${prefix}]: ${msg.content.substring(0, 50)}...`);
  });
}

inMemoryDemo().catch(console.error);
