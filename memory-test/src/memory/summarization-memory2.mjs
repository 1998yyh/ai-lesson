// ============================================================
// 对话历史摘要压缩策略（基于 Token 计数版本）
// ============================================================
// 本文件是 summarization-memory.mjs 的进阶版本，
// 将"是否触发摘要"的判断依据从「消息条数」升级为「token 数量」。
//
// 为什么用 token 而不是消息条数？
// - 消息条数无法反映实际的上下文窗口占用量
//   一条消息可能只有几个字（"好的"），也可能长达几千字（一段代码）
// - 基于 token 计数能更精准地控制发送给 LLM 的上下文大小，
//   避免超出模型的 context window 限制，也能更合理地控制费用
//
// 核心流程：
//   1. 用 js-tiktoken 计算全部历史消息的 token 总数
//   2. 若超过阈值（maxTokens），从后往前保留最近的消息（不超过 keepRecentTokens）
//   3. 剩余的旧消息交给 LLM 生成摘要
//   4. 最终上下文 = [SystemPrompt] + [摘要] + [保留的最近消息]
//
// 与 summarization-memory.mjs 的区别：
// - summarization-memory.mjs：按消息条数判断（如超过 6 条就摘要）
// - 本文件：按 token 数量判断（如超过 200 tokens 就摘要），更精准
// ============================================================

import 'dotenv/config';

import { ChatOpenAI } from '@langchain/openai';
// InMemoryChatMessageHistory — 内存聊天历史管理器（教学用，不持久化）
import { InMemoryChatMessageHistory } from '@langchain/core/chat_history';
// getBufferString — 把消息对象数组转为可读文本，格式："用户: xxx\n助手: xxx"
// 常用于生成摘要时，将消息列表作为 prompt 输入给 LLM
import { AIMessage, HumanMessage, SystemMessage, getBufferString } from '@langchain/core/messages';
// js-tiktoken — OpenAI 开源的 token 计数库的 JS 移植版
// getEncoding("cl100k_base") 获取 GPT-4 / ChatGPT 系列使用的编码器
// 注意：通义千问的实际 tokenizer 可能与 cl100k_base 略有差异，
// 这里用它做近似估算，教学演示足够了
import { getEncoding } from 'js-tiktoken';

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
 * 计算消息数组的总 token 数量
 * 遍历每条消息，将 content 编码后累加 token 数
 *
 * @param {Array} messages - LangChain 消息对象数组
 * @param {Object} encoder - tiktoken 编码器实例
 * @returns {number} 总 token 数
 */
function countTokens(messages, encoder) {
  let total = 0;
  for (const msg of messages) {
    // content 可能是字符串或对象（多模态消息），统一转字符串再编码
    const content = typeof msg.content === 'string' ? msg.content : JSON.stringify(msg.content);
    total += encoder.encode(content).length;
  }
  return total;
}

/**
 * 将历史消息压缩为摘要文本
 * 使用 getBufferString 把消息列表转为可读文本，然后交给 LLM 总结
 *
 * @param {Array} messages - 需要被摘要的消息数组
 * @returns {string} LLM 生成的摘要文本
 */
async function summarizeHistory(messages) {
  if (messages.length === 0) return '';

  // getBufferString 将消息数组转为 "用户: xxx\n助手: xxx" 格式的文本
  // humanPrefix/aiPrefix 控制前缀标签，让摘要 prompt 更直观
  const conversationText = getBufferString(messages, {
    humanPrefix: '用户',
    aiPrefix: '助手',
  });

  // 摘要 prompt 设计要点：
  // 1. 明确要求"保留重要信息"，避免 LLM 过度精简
  // 2. 以 SystemMessage 发送，让 LLM 以指令模式处理
  const summaryPrompt = `请总结以下对话的核心内容，保留重要信息：

${conversationText}

总结：`;

  const summaryResponse = await model.invoke([new SystemMessage(summaryPrompt)]);
  return summaryResponse.content;
}

// ========== 总结策略演示（基于 token 计数） ==========
async function summarizationMemoryDemo() {
  const history = new InMemoryChatMessageHistory();

  // --- 阈值配置 ---
  // maxTokens: 全部历史消息的 token 总数超过此值时，触发摘要压缩
  // keepRecentTokens: 保留最近消息的 token 预算（约占 maxTokens 的 40%）
  // 生产中这两个值需要根据模型的 context window 大小和业务场景调整
  const maxTokens = 200;
  const keepRecentTokens = 80;

  // 获取 cl100k_base 编码器（GPT-4 系列的标准 tokenizer）
  const enc = getEncoding('cl100k_base');

  // --- 模拟多轮对话（红烧肉教学） ---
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

  // 将所有模拟消息添加到聊天历史中
  for (const msg of messages) {
    if (msg.type === 'human') {
      await history.addMessage(new HumanMessage(msg.content));
    } else {
      await history.addMessage(new AIMessage(msg.content));
    }
  }

  let allMessages = await history.getMessages();
  const totalTokens = countTokens(allMessages, enc);

  // --- 核心逻辑：判断是否需要触发摘要 ---
  if (totalTokens >= maxTokens) {
    /**
     * 从后往前扫描消息，累加 token 数，直到达到 keepRecentTokens 上限
     * 这些消息将被"原样保留"，不参与摘要
     * 为什么从后往前？因为最近的消息对当前对话最重要，优先保留
     */
    const recentMessages = [];
    let recentTokens = 0;

    for (let i = allMessages.length - 1; i >= 0; i--) {
      const msg = allMessages[i];
      const content = typeof msg.content === 'string' ? msg.content : JSON.stringify(msg.content);
      const msgTokens = enc.encode(content).length;

      if (recentTokens + msgTokens <= keepRecentTokens) {
        recentMessages.unshift(msg);
        recentTokens += msgTokens;
      } else {
        break;
      }
    }

    // 前面的旧消息 = 全部消息 - 保留的最近消息，交给 LLM 做摘要
    const messagesToSummarize = allMessages.slice(0, allMessages.length - recentMessages.length);
    const summarizeTokens = countTokens(messagesToSummarize, enc);

    console.log('\n💡 Token 数量超过阈值，开始总结...');
    console.log(`📝 将被总结的消息数量: ${messagesToSummarize.length} (${summarizeTokens} tokens)`);
    console.log(`📝 将被保留的消息数量: ${recentMessages.length} (${recentTokens} tokens)`);

    // 调用 LLM 生成旧消息的摘要
    const summary = await summarizeHistory(messagesToSummarize);

    // 清空历史，只保留最近的消息
    // 生产中还需要把 summary 作为 SystemMessage 注入到后续对话中
    await history.clear();
    for (const msg of recentMessages) {
      await history.addMessage(msg);
    }

    console.log(`\n保留消息数量: ${recentMessages.length}`);
    console.log('保留的消息:', recentMessages.map(m => {
      const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content);
      const tokens = enc.encode(content).length;
      return `${m.constructor.name} (${tokens} tokens): ${m.content}`;
    }).join('\n  '));
    console.log(`\n总结内容（不包含保留的消息）: ${summary}`);
  } else {
    console.log(`\nToken 数量 (${totalTokens}) 未超过阈值 (${maxTokens})，无需总结`);
  }
}

summarizationMemoryDemo().catch(console.error);
