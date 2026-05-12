/**
 * 基于 Redis 的对话历史（Chat History）示例
 *
 * 上一个示例 history-test.mjs 用的是 InMemoryChatMessageHistory（内存存储），
 * 程序一退出，对话记录就全丢了。实际生产环境中，我们需要持久化存储对话历史。
 *
 * Redis 是最常见的选择，原因：
 *   1. 速度快 —— Redis 基于内存操作，读写延迟通常在 1ms 以内
 *   2. 天然支持过期时间（TTL）—— 对话历史不用永久保留，设个过期时间自动清理
 *   3. 支持分布式 —— 多个服务实例可以共享同一个 Redis，实现"跨进程记忆"
 *
 * 本示例使用 LangChain 社区包提供的 RedisChatMessageHistory，
 * 底层基于 ioredis 客户端库，消息以 JSON 字符串存储在 Redis List 结构中。
 *
 * 前置条件：
 *   1. 本地需要运行 Redis 服务（默认 localhost:6379）
 *      - Mac: brew install redis && brew services start redis
 *      - Docker: docker run -d -p 6379:6379 redis
 *   2. 已安装 ioredis 依赖（pnpm add ioredis）
 *
 * 运行方式：node memory-test/src/redis-history-test.mjs
 */

import 'dotenv/config';

// ChatOpenAI: LangChain 封装的 OpenAI 兼容聊天模型客户端
import { ChatOpenAI } from '@langchain/openai';
// RedisChatMessageHistory: 基于 Redis 的对话历史存储
// 内部使用 ioredis 连接 Redis，消息用 LPUSH 写入 List，用 LRANGE 读取
import { RedisChatMessageHistory } from "@langchain/community/stores/message/ioredis";
// HumanMessage: 用户发送的消息
// SystemMessage: 系统提示词，定义 AI 的角色和行为规则
import { HumanMessage, SystemMessage } from "@langchain/core/messages";

// --- 初始化 LLM 模型 ---
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

async function redisHistoryDemo() {
  /**
   * 创建 Redis 对话历史实例
   *
   * 和 InMemoryChatMessageHistory 对比：
   *   - InMemory: new InMemoryChatMessageHistory()    → 数据在内存中，进程结束就没了
   *   - Redis:    new RedisChatMessageHistory({...})   → 数据在 Redis 中，重启后还在
   *
   * 关键参数说明：
   *   - sessionId: 会话标识符，相当于"房间号"
   *     不同用户 / 不同对话用不同 sessionId，消息就不会串
   *     在 Redis 中实际存储的 key 就是这个 sessionId
   *   - sessionTTL: 会话过期时间（单位：秒）
   *     超过这个时间没有新消息，Redis 会自动删除整个对话历史
   *     这里设置 300 秒（5分钟），生产环境通常设几小时到几天
   *   - url: Redis 连接地址，格式 redis://[密码@]主机:端口
   */
  const history = new RedisChatMessageHistory({
    sessionId: "cooking-chat-demo-001",
    sessionTTL: 300,
    url: "redis://localhost:6379",
  });

  // 先清空这个 session 之前的历史（方便每次运行演示都是干净状态）
  await history.clear();
  console.log("已清空历史记录，开始新对话\n");

  const systemMessage = new SystemMessage(
    "你是一个友好、幽默的做菜助手，喜欢分享美食和烹饪技巧。"
  );

  // --- 第一轮对话 ---
  console.log("[第一轮对话]");
  const userMessage1 = new HumanMessage("你今天吃的什么？");
  await history.addMessage(userMessage1);

  const messages1 = [systemMessage, ...(await history.getMessages())];
  const response1 = await model.invoke(messages1);
  await history.addMessage(response1);

  console.log(`用户: ${userMessage1.content}`);
  console.log(`助手: ${response1.content}\n`);

  // --- 第二轮对话（验证 Redis 中的"记忆"）---
  // 和内存版一样，"好吃吗？"需要上下文才能理解
  // 区别在于：即使程序崩溃重启，只要 sessionId 相同，历史记录还在 Redis 里
  console.log("[第二轮对话 - 基于 Redis 历史记录]");
  const userMessage2 = new HumanMessage("好吃吗？");
  await history.addMessage(userMessage2);

  const messages2 = [systemMessage, ...(await history.getMessages())];
  const response2 = await model.invoke(messages2);
  await history.addMessage(response2);

  console.log(`用户: ${userMessage2.content}`);
  console.log(`助手: ${response2.content}\n`);

  // --- 展示完整的历史消息列表 ---
  console.log("[Redis 中的历史消息记录]");
  const allMessages = await history.getMessages();
  console.log(`共保存了 ${allMessages.length} 条消息（存储在 Redis key: cooking-chat-demo-001）：`);
  allMessages.forEach((msg, index) => {
    const type = msg.type;
    const prefix = type === 'human' ? '用户' : '助手';
    console.log(`  ${index + 1}. [${prefix}]: ${msg.content.substring(0, 50)}...`);
  });

  /**
   * 重要提示：Redis 版本的 history 没有 disconnect/close 方法
   * ioredis 客户端是在 RedisChatMessageHistory 内部创建的
   * 需要手动退出进程，否则 ioredis 的连接会让 Node.js 进程一直挂着
   */
  console.log("\n演示完成，退出进程...");
  process.exit(0);
}

redisHistoryDemo().catch((err) => {
  console.error("出错了：", err.message);
  console.error("\n如果是连接错误，请确认 Redis 服务是否在运行：");
  console.error("  Mac:    brew services start redis");
  console.error("  Docker: docker run -d -p 6379:6379 redis");
  process.exit(1);
});
