// ============================================================
// 文件系统持久化对话历史示例
// ============================================================
// 本文件演示如何使用 FileSystemChatMessageHistory 将对话历史
// 持久化到本地 JSON 文件，实现跨会话的上下文记忆能力。
//
// 学习要点：
// 1. 对话历史的文件存储机制
// 2. sessionId 的作用（区分不同用户/会话）
// 3. 如何在多轮对话中累积上下文
// ============================================================

import 'dotenv/config';

import { ChatOpenAI } from '@langchain/openai';
import { FileSystemChatMessageHistory } from '@langchain/community/stores/message/file_system';
import { AIMessage, HumanMessage, SystemMessage } from '@langchain/core/messages';

import path from 'node:path';

// --- LLM 模型初始化 ---
// 使用通义千问模型，通过 OpenAI 兼容接口调用
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0, // 温度设为 0，确保回复稳定可复现
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

/**
 * 文件系统对话历史演示函数
 *
 * 功能说明：
 * - 创建一个基于文件系统的对话历史管理器
 * - 演示两轮对话，每轮对话后都会自动保存到 JSON 文件
 * - 第二轮对话能够"记住"第一轮的内容（通过读取文件恢复历史）
 *
 * 关键概念：
 * - filePath: 对话历史存储的文件路径
 * - sessionId: 会话标识符，用于区分不同用户或不同对话场景
 * - addMessage: 将消息追加到历史记录（自动写入文件）
 * - getMessages: 从文件读取完整的历史消息列表
 */
async function fileHistoryDemo() {
  // --- 配置存储路径和会话 ID ---
  // filePath: 对话历史将保存在项目根目录的 chat_history.json 文件中
  // sessionId: 用于标识当前会话，不同 sessionId 的对话会存储在不同的文件或命名空间中
  const filePath = path.join(process.cwd(), 'chat_history.json');
  const sessionId = 'user_session_001';

  // --- 系统提示词 ---
  // 定义 AI 助手的角色和行为风格，这条消息不会被保存到历史记录中
  // 每次调用 LLM 时都需要手动拼接到消息列表的开头
  const systemMessage = new SystemMessage(
    '你是一个友好的做菜助手，喜欢分享美食和烹饪技巧。',
  );

  // ============================================================
  // 第一轮对话：用户询问红烧肉的做法
  // ============================================================
  console.log('[第一轮对话]');

  // 创建文件系统历史管理器实例
  // 注意：FileSystemChatMessageHistory 会在首次 addMessage 时自动创建文件
  const history = new FileSystemChatMessageHistory({
    filePath: filePath,
    sessionId: sessionId,
  });

  // 用户消息：询问红烧肉的做法
  const userMessage1 = new HumanMessage('红烧肉怎么做');
  await history.addMessage(userMessage1); // 保存用户消息到文件

  // 构造完整的消息列表：系统提示词 + 历史消息
  // getMessages() 会从文件中读取所有历史消息（此时只有 userMessage1）
  const messages1 = [systemMessage, ...(await history.getMessages())];

  // 调用 LLM 生成回复
  const response1 = await model.invoke(messages1);
  await history.addMessage(response1); // 保存 AI 回复到文件

  console.log(`用户: ${userMessage1.content}`);
  console.log(`助手: ${response1.content}`);
  console.log(`✓ 对话已保存到文件: ${filePath}\n`);

  // ============================================================
  // 第二轮对话：用户追问"好吃吗？"
  // ============================================================
  // 关键点：此时 history.getMessages() 会返回完整的历史记录
  // 包括：userMessage1 + response1 + userMessage2
  // 这样 LLM 就能"记住"之前讨论的是红烧肉，理解"好吃吗"指的是红烧肉
  console.log('[第二轮对话]');

  const userMessage2 = new HumanMessage('好吃吗？');
  await history.addMessage(userMessage2); // 追加到历史记录

  // 再次构造消息列表，此时 getMessages() 返回的是完整的三条消息
  const messages2 = [systemMessage, ...(await history.getMessages())];

  const response2 = await model.invoke(messages2);
  await history.addMessage(response2); // 保存第二轮回复

  console.log(`用户: ${userMessage2.content}`);
  console.log(`助手: ${response2.content}`);
  console.log(`✓ 对话已更新到文件\n`);
}

// --- 程序入口 ---
// 执行演示函数，捕获并打印可能的错误
fileHistoryDemo().catch(console.error);
