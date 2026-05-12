// ============================================================
// 对话历史摘要压缩策略示例
// ============================================================
// 本文件演示"摘要压缩"策略：当对话历史过长时，用 LLM 把旧消息
// 压缩成一段摘要文本，只保留最近几轮原始对话。
//
// 与截断策略（truncation-memory.mjs）的区别：
// - 截断：直接丢弃旧消息，信息永久丢失
// - 摘要：用 LLM 把旧消息"浓缩"成一段总结，保留关键信息
//
// 生产中通常采用"摘要 + 滑动窗口"组合：
//   [SystemPrompt] + [历史摘要] + [最近 N 轮原始对话] + [当前输入]
//
// 学习要点：
// 1. 何时触发摘要（消息数阈值 / token 阈值）
// 2. 如何用 getBufferString 把消息列表转为可读文本
// 3. 摘要 prompt 的设计技巧
// ============================================================

import 'dotenv/config';

import { ChatOpenAI } from '@langchain/openai';
// InMemoryChatMessageHistory — 内存聊天历史管理器（教学用，不持久化）
import { InMemoryChatMessageHistory } from '@langchain/core/chat_history';
// getBufferString — LangChain 工具函数，把消息对象数组转换为人类可读的字符串
// 格式如："用户: xxx\n助手: xxx"，常用于生成摘要时的输入文本
import { AIMessage, HumanMessage, SystemMessage, getBufferString } from '@langchain/core/messages';

// --- LLM 模型初始化 ---
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

/**
 * 将历史消息压缩为摘要文本
 *
 * 这是摘要策略的核心函数。它做了两件事：
 * 1. 用 getBufferString() 把消息对象转为"用户: xxx\n助手: xxx"格式的纯文本
 * 2. 把纯文本塞给 LLM，让它提取关键信息生成摘要
 *
 * 为什么用 SystemMessage 而不是 HumanMessage 发送 prompt？
 * - 摘要任务是"系统级"的内部操作，不是用户发起的对话
 * - 用 SystemMessage 可以避免干扰模型对"用户意图"的理解
 *
 * @param {Array} messages - 需要被压缩的 LangChain 消息对象数组
 * @returns {string} 摘要文本
 */
async function summarizeHistory(messages) {
  if (messages.length === 0) return '';

  // getBufferString 会把消息数组转成这样的格式：
  //   用户: 我想学做红烧肉
  //   助手: 当然可以！红烧肉是...
  // humanPrefix/aiPrefix 控制前缀文本，默认是 "Human"/"AI"
  const conversationText = getBufferString(messages, {
    humanPrefix: '用户',
    aiPrefix: '助手',
  });

  // 摘要 prompt 设计要点：
  // - 明确要求"保留重要信息"，避免 LLM 过度精简
  // - 直接把对话文本内联，不要用额外的消息轮次
  const summaryPrompt = `请总结以下对话的核心内容，保留重要信息：

${conversationText}

总结：`;

  const summaryResponse = await model.invoke([new SystemMessage(summaryPrompt)]);
  return summaryResponse.content;
}

// ============================================================
// 摘要策略演示：模拟多轮做菜对话，触发摘要压缩
// ============================================================
async function summarizationMemoryDemo() {
  const history = new InMemoryChatMessageHistory();

  // --- 摘要触发条件 ---
  // 当消息总数 >= maxMessages 时，触发摘要压缩
  // 生产中更常用 token 数量作为阈值（更精准），这里用消息数简化演示
  const maxMessages = 6;

  // 模拟 5 轮完整的红烧肉教学对话（共 10 条消息）
  const messages = [
    { type: 'human', content: '我想学做红烧肉，你能教我吗？' },
    { type: 'ai', content: '当然可以！红烧肉是一道经典的中式菜肴。首先需要准备五花肉、冰糖、生抽、老抽、料酒等材料。' },
    { type: 'human', content: '五花肉需要切多大块？' },
    { type: 'ai', content: '建议切成3-4厘米见方的块，这样既容易入味，口感也更好。切好后可以用开水焯一下去除血沫。' },
    { type: 'human', content: '炒糖色的时候有什么技巧吗？' },
    { type: 'ai', content: '炒糖色是关键步骤。用小火慢慢炒，等冰糖完全融化变成焦糖色，冒小泡时就可以下肉了。注意不要炒过头，否则会发苦。' },
    { type: 'human', content: '需要炖多长时间？' },
    { type: 'ai', content: '一般需要炖40-60分钟，用小火慢炖，直到肉变得软糯入味。可以用筷子戳一下，能轻松戳透就说明好了。' },
    { type: 'human', content: '最后收汁的时候要注意什么？' },
    { type: 'ai', content: '收汁时要用大火，不断翻动，让汤汁均匀包裹在肉块上。看到汤汁变得浓稠，颜色红亮就可以出锅了。' },
  ];

  for (const msg of messages) {
    if (msg.type === 'human') {
      await history.addMessage(new HumanMessage(msg.content));
    } else {
      await history.addMessage(new AIMessage(msg.content));
    }
  }

  let allMessages = await history.getMessages();

  console.log(`原始消息数量: ${allMessages.length}`);
  console.log('原始消息:', allMessages.map(m => `${m.constructor.name}: ${m.content}`).join('\n  '));

  // --- 判断是否需要触发摘要 ---
  if (allMessages.length >= maxMessages) {
    // keepRecent: 保留最近几条原始消息
    // 保留原始消息的原因：最近的对话上下文最重要，摘要会丢失细节和语气
    const keepRecent = 2;

    // 把消息列表一分为二：
    //   messagesToSummarize: 旧消息 → 交给 LLM 压缩成摘要
    //   recentMessages:      新消息 → 原样保留
    const recentMessages = allMessages.slice(-keepRecent);
    const messagesToSummarize = allMessages.slice(0, -keepRecent);

    console.log('\n历史消息过多，开始总结...');
    console.log(`将被总结的消息数量: ${messagesToSummarize.length}`);
    console.log(`将被保留的消息数量: ${recentMessages.length}`);

    // 调用 LLM 生成摘要（这一步会消耗 API 调用）
    const summary = await summarizeHistory(messagesToSummarize);

    /**
     * 清空历史并重建
     *
     * 在生产环境中，摘要通常不会替换历史记录，而是：
     * 1. 原始消息归档到数据库（保留完整记录，方便回溯）
     * 2. 摘要单独存储，作为后续对话的上下文前缀
     * 3. 每次调用 LLM 时拼接为：[系统提示 + 摘要 + 最近 N 轮]
     *
     * 这里为了演示简单，直接清空内存历史
     */
    await history.clear();
    for (const msg of recentMessages) {
      await history.addMessage(msg);
    }

    console.log(`\n保留消息数量: ${recentMessages.length}`);
    console.log('保留的消息:', recentMessages.map(m => `${m.constructor.name}: ${m.content}`).join('\n  '));
    console.log(`\n总结内容（不包含保留的消息）: ${summary}`);
  } else {
    console.log('\n消息数量未超过阈值，无需总结');
  }
}

// --- 程序入口 ---
summarizationMemoryDemo().catch(console.error);
