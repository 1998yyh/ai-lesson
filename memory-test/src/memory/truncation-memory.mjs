// ============================================================
// 对话历史截断策略示例
// ============================================================
// 本文件演示两种控制对话历史长度的截断方式：
//   1. 按消息数量截断 — 最简单直观，保留最近 N 条消息
//   2. 按 token 数量截断 — 更精准地控制上下文窗口占用
//
// 为什么需要截断？
// LLM 的上下文窗口有限（如 qwen-plus 约 128K tokens），
// 如果把所有历史消息全塞进去，不仅会超出限制导致报错，
// 而且会浪费 token 费用、拖慢响应速度。
// 截断是最基础的上下文管理策略，生产中通常与摘要、RAG 配合使用。
//
// 学习要点：
// 1. InMemoryChatMessageHistory 的基本用法（纯内存，不持久化）
// 2. 手动截断 vs LangChain trimMessages API
// 3. js-tiktoken 库的 token 计数方法
// ============================================================

// InMemoryChatMessageHistory — LangChain 内置的内存聊天历史管理器
// 所有消息存在进程内存中，进程退出即丢失，适合教学演示
import { InMemoryChatMessageHistory } from '@langchain/core/chat_history';
// trimMessages — LangChain 提供的消息截断工具函数
// 支持按 token 数量自动截断消息列表，比手动 slice 更智能
import { AIMessage, HumanMessage, trimMessages } from '@langchain/core/messages';
// js-tiktoken — OpenAI 开源的 token 计数库的 JS 移植版
// 用于精确计算文本会消耗多少 token（不同编码方案结果不同）
import { getEncoding } from 'js-tiktoken';

// ============================================================
// 示例 1：按消息数量截断（最简单的策略）
// ============================================================
// 原理：无论消息多长多短，只保留最近 N 条
// 优点：实现简单，O(1) 复杂度
// 缺点：不考虑消息长度，可能浪费上下文空间（短消息多）或仍然超限（长消息多）
async function messageCountTruncation() {
  const history = new InMemoryChatMessageHistory();
  const maxMessages = 4; // 只保留最近 4 条消息（2 轮对话）

  // 模拟 5 轮对话（共 10 条消息），观察截断后只保留最后 2 轮
  const messages = [
    { type: 'human', content: '我叫张三' },
    { type: 'ai', content: '你好张三，很高兴认识你！' },
    { type: 'human', content: '我今年25岁' },
    { type: 'ai', content: '25岁正是青春年华，有什么我可以帮助你的吗？' },
    { type: 'human', content: '我喜欢编程' },
    { type: 'ai', content: '编程很有趣！你主要用什么语言？' },
    { type: 'human', content: '我住在北京' },
    { type: 'ai', content: '北京是个很棒的城市！' },
    { type: 'human', content: '我的职业是软件工程师' },
    { type: 'ai', content: '软件工程师是个很有前景的职业！' },
  ];

  for (const msg of messages) {
    if (msg.type === 'human') {
      await history.addMessage(new HumanMessage(msg.content));
    } else {
      await history.addMessage(new AIMessage(msg.content));
    }
  }

  let allMessages = await history.getMessages();

  // 核心操作：用 Array.slice(-N) 保留最后 N 条消息
  // 注意：截断后 LLM 将"忘记"张三的名字、年龄、爱好等早期信息
  // 这就是按数量截断的缺陷 — 重要信息可能在早期对话中被丢弃
  const trimmedMessages = allMessages.slice(-maxMessages);

  console.log(`保留消息数量: ${trimmedMessages.length}`);
  console.log('保留的消息:', trimmedMessages.map(m => `${m.constructor.name}: ${m.content}`).join('\n  '));
}

/**
 * 计算消息数组的总 token 数量
 *
 * 为什么不能用字符串长度代替 token 数？
 * - 中文：1 个汉字通常占 1~2 个 token
 * - 英文：1 个单词通常占 1~3 个 token
 * - 特殊符号和代码的 token 化更不规律
 * 所以必须用 tiktoken 精确计算，否则可能低估/高估上下文占用
 *
 * @param {Array} messages - LangChain 消息对象数组
 * @param {Object} encoder - tiktoken 编码器实例
 * @returns {number} 总 token 数量
 */
function countTokens(messages, encoder) {
  let total = 0;
  for (const msg of messages) {
    // content 可能是字符串或结构化对象（如带图片的多模态消息），需要统一处理
    const content = typeof msg.content === 'string' ? msg.content : JSON.stringify(msg.content);
    total += encoder.encode(content).length;
  }
  return total;
}

// ============================================================
// 示例 2：按 token 数量截断（更精准的策略）
// ============================================================
// 原理：从最新消息开始往前累加 token 数，直到接近上限为止
// 优点：精准控制上下文窗口占用，不会浪费也不会超限
// 缺点：需要额外的 token 计数开销（对于短对话可忽略不计）
//
// LangChain 提供了 trimMessages() 函数，封装了这个逻辑：
// - strategy: "last" → 保留最近的消息（从尾部开始截取）
// - strategy: "first" → 保留最早的消息（从头部开始截取）
async function tokenCountTruncation() {
  const history = new InMemoryChatMessageHistory();
  const maxTokens = 100; // 限制最多 100 个 token

  // cl100k_base 是 GPT-3.5/GPT-4 使用的编码方案
  // 通义千问实际使用不同的 tokenizer，但 cl100k_base 作为近似估算足够用
  const enc = getEncoding('cl100k_base');

  const messages = [
    { type: 'human', content: '我叫李四' },
    { type: 'ai', content: '你好李四，很高兴认识你！' },
    { type: 'human', content: '我是一名设计师' },
    { type: 'ai', content: '设计师是个很有创造力的职业！你主要做什么类型的设计？' },
    { type: 'human', content: '我喜欢艺术和音乐' },
    { type: 'ai', content: '艺术和音乐都是很好的爱好，它们能激发创作灵感。' },
    { type: 'human', content: '我擅长 UI/UX 设计' },
    { type: 'ai', content: 'UI/UX 设计非常重要，好的用户体验能让产品更成功！' },
  ];

  for (const msg of messages) {
    if (msg.type === 'human') {
      await history.addMessage(new HumanMessage(msg.content));
    } else {
      await history.addMessage(new AIMessage(msg.content));
    }
  }

  let allMessages = await history.getMessages();

  /**
   * trimMessages 核心参数说明：
   * - maxTokens: token 上限，截断后的消息总 token 不超过此值
   * - tokenCounter: 自定义的 token 计数函数（异步），接收消息数组返回总 token 数
   * - strategy: "last" 保留最新的消息（最常用），"first" 保留最早的消息
   *
   * 内部逻辑：从最新消息开始，逐条往前累加 token，一旦超过 maxTokens 就停止
   */
  const trimmedMessages = await trimMessages(allMessages, {
    maxTokens: maxTokens,
    tokenCounter: async (msgs) => countTokens(msgs, enc),
    strategy: 'last',
  });

  const totalTokens = countTokens(trimmedMessages, enc);

  console.log(`总 token 数: ${totalTokens}/${maxTokens}`);
  console.log(`保留消息数量: ${trimmedMessages.length}`);
  console.log('保留的消息:', trimmedMessages.map(m => {
    const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content);
    const tokens = enc.encode(content).length;
    return `${m.constructor.name} (${tokens} tokens): ${content}`;
  }).join('\n  '));
}

// --- 程序入口：依次运行两种截断策略的演示 ---
async function runAll() {
  console.log('========== 1. 按消息数量截断 ==========');
  await messageCountTruncation();
  console.log('\n========== 2. 按 token 数量截断 ==========');
  await tokenCountTruncation();
}

runAll().catch(console.error);
