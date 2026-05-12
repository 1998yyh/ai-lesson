# Agent Memory 机制解析

> 聚焦 Agent 记忆系统的核心知识点：短期记忆、长期记忆、上下文压缩、向量检索、生产架构，以及关键 Node.js / LangChain.js 代码片段。

---

## 目录

1. Memory 的本质
2. 短期记忆 STM
3. 长期记忆 LTM
4. 上下文窗口管理
5. 摘要压缩机制
6. Retrieval Memory 检索式记忆
7. Milvus 向量记忆
8. 生产级 Memory 架构
9. 核心代码片段
10. 最佳实践总结

---

## 1. Memory 的本质

LLM 本身没有真正的“记忆”。

它每次调用只看本次请求中的内容：

```text
System Prompt + Messages + 当前用户输入
```

所以 Agent Memory 的本质不是让模型内部变聪明，而是：

```text
在模型调用前，应用程序把相关历史内容重新组织后塞进上下文。
```

也就是说：

- 模型不负责保存历史
- 应用层负责保存、筛选、压缩、召回历史
- Prompt 中出现的历史，才是模型当前能“记得”的内容

---

## 2. 为什么需要 Memory？

没有 Memory，多轮对话会断片。

```text
用户：红烧肉怎么做？
助手：先准备五花肉、冰糖、生抽、老抽……

用户：那要炖多久？
```

如果第二轮没有带上第一轮历史，模型不知道“那”指的是红烧肉。

Memory 要解决四个问题：

| 问题 | 说明 |
|---|---|
| 上下文连贯 | 理解“继续”“刚才那个”“它” |
| 用户个性化 | 记住用户偏好、身份、长期事实 |
| 历史回忆 | 能找回很久之前聊过的内容 |
| 成本控制 | 不把全量历史粗暴塞进 Prompt |

---

## 3. STM：短期记忆

STM，Short-Term Memory，短期记忆。

它主要服务于当前会话，让模型理解最近几轮对话。

### 特点

| 维度 | 说明 |
|---|---|
| 作用范围 | 当前会话 / 当前任务 |
| 存储对象 | 原始 Message 列表 |
| 典型介质 | 内存、文件、Redis |
| 读取方式 | 直接拼进 Prompt |
| 核心问题 | 不能无限增长 |

### 本质

```text
每轮对话后，把 HumanMessage / AIMessage 保存起来；
下一轮调用模型时，再把历史 messages 一起传入。
```

---

## 4. STM 核心代码：内存历史

```javascript
import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';
import { InMemoryChatMessageHistory } from '@langchain/core/chat_history';
import { HumanMessage, SystemMessage } from '@langchain/core/messages';

const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

const history = new InMemoryChatMessageHistory();
const systemMessage = new SystemMessage('你是一个友好的做菜助手。');

const userMessage = new HumanMessage('红烧肉怎么做？');
await history.addMessage(userMessage);

const response = await model.invoke([
  systemMessage,
  ...(await history.getMessages()),
]);

await history.addMessage(response);
```

重点：

```text
记忆不是模型自己存的，是 history.getMessages() 又塞回去了。
```

---

## 5. 文件记忆：持久化但不适合生产

文件记忆把消息保存成本地 JSON。

```javascript
import { FileSystemChatMessageHistory } from '@langchain/community/stores/message/file_system';

const history = new FileSystemChatMessageHistory({
  filePath: './chat_history.json',
  sessionId: 'user_session_001',
});

await history.addMessage(new HumanMessage('我想学做红烧肉'));
const messages = await history.getMessages();
```

### 优点

- 程序重启后历史还在
- 适合教学和本地调试

### 缺点

| 缺点 | 原因 |
|---|---|
| 性能差 | 每次全量读写 JSON |
| 并发风险 | 多进程写同一文件会冲突 |
| 无语义检索 | 只能全量读出来 |
| 不适合大规模 | 会话多了文件管理混乱 |

结论：

```text
文件记忆适合教学，不适合生产。
```

---

## 6. Redis 记忆：生产热数据

Redis 适合保存当前活跃会话的最近消息。

```javascript
import { RedisChatMessageHistory } from '@langchain/community/stores/message/ioredis';

const history = new RedisChatMessageHistory({
  sessionId: 'cooking-chat-demo-001',
  sessionTTL: 300,
  url: 'redis://localhost:6379',
});

await history.addMessage(new HumanMessage('我叫张三'));
const messages = await history.getMessages();
```

### Redis 适合什么？

- 当前活跃会话
- 最近 N 轮消息
- 带 TTL 的临时上下文
- 多个服务实例共享会话状态

### Redis 不适合什么？

- 永久保存全部历史
- 做复杂审计分析
- 做语义检索

生产里一般是：

```text
Redis 保存热数据，PostgreSQL / MongoDB 做冷归档。
```

---

## 7. STM 的核心问题：上下文爆炸

如果每轮都把所有历史塞给模型，会出现上下文爆炸。

```text
SystemPrompt + message_1 + message_2 + ... + message_999 + 当前问题
```

问题：

- Token 成本越来越高
- 响应越来越慢
- 超出模型 context window
- 早期无关内容干扰当前回答

所以 STM 必须做上下文管理：

```text
截断、摘要、检索、结构化压缩
```

---

## 8. 截断策略：保留最近消息

最简单的上下文控制：只保留最近 N 条。

```javascript
const maxMessages = 6;
const allMessages = await history.getMessages();
const trimmedMessages = allMessages.slice(-maxMessages);
```

### 优点

- 简单
- 快
- 不需要额外模型调用

### 缺点

- 不看消息重要性
- 早期关键事实可能直接丢掉
- 消息条数不等于 token 数

一句话：

```text
截断能防爆，但会失忆。
```

---

## 9. Token 截断：更精确控制窗口

按消息条数截断太粗糙，按 token 截断更合理。

```javascript
import { trimMessages } from '@langchain/core/messages';
import { getEncoding } from 'js-tiktoken';

const enc = getEncoding('cl100k_base');

function countTokens(messages, encoder) {
  let total = 0;
  for (const msg of messages) {
    const content = typeof msg.content === 'string'
      ? msg.content
      : JSON.stringify(msg.content);
    total += encoder.encode(content).length;
  }
  return total;
}

const trimmedMessages = await trimMessages(allMessages, {
  maxTokens: 1000,
  tokenCounter: async (msgs) => countTokens(msgs, enc),
  strategy: 'last',
});
```

关键点：

```text
从最新消息往前保留，直到 token 接近上限。
```

---

## 10. 摘要压缩：保留旧历史的核心信息

截断会直接丢弃旧消息，摘要压缩则把旧消息浓缩成一段 summary。

典型上下文结构：

```text
SystemPrompt
+ 历史摘要 summary
+ 最近 N 轮原始对话
+ 当前用户输入
```

### 摘要适合解决什么？

- 长对话持续进行
- 早期信息仍有价值
- 需要控制 token 成本
- 不要求完整保留每句话

---

## 11. 摘要核心代码

```javascript
import { getBufferString, SystemMessage } from '@langchain/core/messages';

async function summarizeHistory(messages) {
  if (messages.length === 0) return '';

  const conversationText = getBufferString(messages, {
    humanPrefix: '用户',
    aiPrefix: '助手',
  });

  const summaryPrompt = `请总结以下对话的核心内容，保留重要事实和结论：

${conversationText}

总结：`;

  const summaryResponse = await model.invoke([
    new SystemMessage(summaryPrompt),
  ]);

  return summaryResponse.content;
}
```

这段代码做了两件事：

1. 把 Message 对象转成可读文本
2. 让 LLM 把旧历史压缩成 summary

---

## 12. 摘要 + 最近消息组合

```javascript
const keepRecent = 4;
const recentMessages = allMessages.slice(-keepRecent);
const messagesToSummarize = allMessages.slice(0, -keepRecent);

const summary = await summarizeHistory(messagesToSummarize);

const contextMessages = [
  systemMessage,
  new SystemMessage(`历史对话摘要：${summary}`),
  ...recentMessages,
  new HumanMessage(userInput),
];

const response = await model.invoke(contextMessages);
```

### 为什么最近消息保留原文？

因为最近对话通常包含：

- 当前指代关系
- 语气和上下文细节
- 用户刚刚提出的限制条件

摘要适合压缩旧历史，不适合替代所有上下文。

---

## 13. LTM：长期记忆

LTM，Long-Term Memory，长期记忆。

它不是保存所有聊天记录，而是保存“长期值得记住的信息”。

### 应该写入 LTM 的内容

- 用户身份：职业、角色、背景
- 长期偏好：技术栈、口味、表达风格
- 稳定事实：长期项目、固定约束
- 重要决策：不可逆选择、已确认方案
- 用户明确要求：记住、以后都、不要再

### 不应该写入 LTM 的内容

- 临时闲聊
- 一次性任务状态
- 模型自己编出来的回答
- 能从代码 / git / 数据库重新查到的信息
- 没有长期价值的寒暄

---

## 14. LTM 写入流水线

长期记忆写入一般不是同步硬塞，而是一条流水线：

```text
对话文本
  → 记忆抽取 Extract
  → 重要性评分 Importance
  → 去重 Deduplicate
  → 冲突检测 Conflict Check
  → Embedding 向量化
  → Upsert 到向量库 / 数据库
```

关键原则：

```text
不是每句话都存，而是抽取长期有用的事实。
```

否则记忆库会变垃圾场，召回质量直接爆炸。

---

## 15. 记忆抽取 Tool Schema 示例

```javascript
const EXTRACT_TOOL = {
  name: 'save_memory',
  input_schema: {
    type: 'object',
    properties: {
      memories: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            type: { enum: ['semantic', 'episodic', 'procedural'] },
            content: { type: 'string', description: '第三人称、自包含' },
            subject: { type: 'string', description: 'user / project / file:xxx' },
            importance: { type: 'integer', minimum: 1, maximum: 10 },
            ttl_days: { type: 'integer' },
          },
          required: ['type', 'content', 'subject', 'importance', 'ttl_days'],
        },
      },
    },
  },
};
```

为什么用 Tool Schema？

```text
比裸 prompt 让模型吐 JSON 稳得多。
```

---

## 16. LTM 的三种类型

| 类型 | 存什么 | 例子 |
|---|---|---|
| Semantic 语义记忆 | 稳定事实、偏好、知识 | 用户喜欢 TypeScript |
| Episodic 情景记忆 | 具体事件、时间、上下文 | 2026-05-12 用户调试过 Redis |
| Procedural 程序记忆 | 操作流程、习惯、规则 | 部署前先 test 再 build |

实现上通常是同一套存储，通过 metadata 区分：

```javascript
{
  content: '用户偏好使用中文注释',
  type: 'semantic',
  subject: 'user',
  importance: 8,
  created_at: Date.now()
}
```

---

## 17. 重要性评分 importance

不是所有记忆都值得长期保存。

| 分数 | 含义 | 例子 |
|---|---|---|
| 9-10 | 身份、安全、不可逆决策 | 用户花生过敏、系统已上线 |
| 7-8 | 长期偏好、技术选型 | 项目统一用 PostgreSQL |
| 5-6 | 一般事实、近期目标 | 正在做 v2 重构 |
| 3-4 | 临时上下文 | 今天临时加班 |
| 1-2 | 闲聊寒暄 | 今天天气不错 |

常见过滤规则：

```javascript
if (memory.importance < 5) {
  return; // 低价值记忆不写入长期库
}
```

---

## 18. 去重与冲突检测

长期记忆库必须防止重复和矛盾。

### 去重

```text
新记忆 embedding
  → 查询 Top-1 相似旧记忆
  → 相似度 >= 0.92
  → 更新旧记忆，而不是插入新记忆
```

### 冲突

```text
旧记忆：用户使用 MySQL
新记忆：用户现在统一改用 PostgreSQL
```

处理方式：

- 同 subject 下检测冲突
- 新事实更可靠则覆盖
- 高风险冲突让用户确认

---

## 19. 智能 Upsert 伪代码

```javascript
async function smartUpsert(collection, memory, embed) {
  if (memory.importance < 5) return;

  const conflict = await detectConflict(memory);
  if (conflict) {
    await collection.delete({ ids: [conflict.oldId] });
  }

  const dedup = await findSimilar(memory, 0.92);
  if (dedup) {
    return collection.update({
      ids: [dedup.id],
      metadatas: [{ ...dedup.meta, updated_at: Date.now() }],
    });
  }

  await collection.add({
    ids: [crypto.randomUUID()],
    embeddings: [await embed(memory.content)],
    documents: [memory.content],
    metadatas: [{ ...memory, created_at: Date.now(), access_count: 0 }],
  });
}
```

重点：

```text
过滤 → 冲突 → 去重 → 插入
```

顺序别乱，乱了就是埋雷。

---

## 20. 遗忘机制 Forgetting

长期记忆不是只增不删。

需要遗忘机制，否则记忆库会越来越脏。

常见触发器：

- 硬 TTL 到期删除
- 低分记忆清理
- 容量超过上限后淘汰低价值记忆
- 用户主动要求“忘掉关于 X 的事”

### 记忆评分

```javascript
function score(meta, now = Date.now()) {
  const idle = (now - meta.last_accessed) / 86400_000;
  const recency = Math.exp(-idle / 30);
  const freq = Math.log(1 + meta.access_count);
  const imp = meta.importance / 10;

  return imp * 0.5 + recency * 0.3 + freq * 0.2;
}
```

---

## 21. Retrieval Memory：按需召回

Retrieval Memory 的核心不是“保存”，而是“召回”。

```text
用户当前问题
  → query embedding
  → 向量库相似度搜索
  → Top-K 相关历史
  → 注入 Prompt
```

它解决的问题：

- 不把全量历史塞进上下文
- 只取当前问题相关的历史
- 支持跨会话长期回忆

---

## 22. Embedding 初始化代码

```javascript
import { OpenAIEmbeddings } from '@langchain/openai';

const VECTOR_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.DASHSCOPE_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
  dimensions: VECTOR_DIM,
});

async function getEmbedding(text) {
  return embeddings.embedQuery(text);
}
```

关键点：

```text
文本不能直接做语义检索，必须先变成向量。
```

---

## 23. Milvus Collection 核心结构

```javascript
await client.createCollection({
  collection_name: 'conversations',
  fields: [
    {
      name: 'id',
      data_type: DataType.VarChar,
      max_length: 50,
      is_primary_key: true,
    },
    {
      name: 'vector',
      data_type: DataType.FloatVector,
      dim: 1024,
    },
    {
      name: 'content',
      data_type: DataType.VarChar,
      max_length: 5000,
    },
    {
      name: 'round',
      data_type: DataType.Int64,
    },
    {
      name: 'timestamp',
      data_type: DataType.VarChar,
      max_length: 100,
    },
  ],
});
```

核心字段：

```text
id 标识记录，vector 用于搜索，content 用于回填 Prompt。
```

---

## 24. Milvus 索引核心代码

```javascript
await client.createIndex({
  collection_name: 'conversations',
  field_name: 'vector',
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
});

await client.loadCollection({
  collection_name: 'conversations',
});
```

### IVF_FLAT 是什么？

```text
IVF：先把向量聚类分桶
FLAT：进入候选桶后，用原始向量精确计算
```

### COSINE 是什么？

```text
比较两个向量方向是否接近，适合文本语义检索。
```

---

## 25. 写入对话向量

```javascript
const conversationText = `用户: ${input}\n助手: ${response.content}`;
const convVector = await getEmbedding(conversationText);

await client.insert({
  collection_name: 'conversations',
  data: [
    {
      id: `conv_${Date.now()}`,
      vector: convVector,
      content: conversationText,
      round: roundIndex,
      timestamp: new Date().toISOString(),
    },
  ],
});
```

这一步完成：

```text
原始对话 → 向量化 → 存进向量数据库
```

后续用户提问时，就能按语义相似度找回来。

---

## 26. 检索相关历史

```javascript
async function retrieveRelevantConversations(query, k = 2) {
  const queryVector = await getEmbedding(query);

  const searchResult = await client.search({
    collection_name: 'conversations',
    vector: queryVector,
    limit: k,
    metric_type: MetricType.COSINE,
    output_fields: ['id', 'content', 'round', 'timestamp'],
  });

  return searchResult.results;
}
```

重点：

```text
当前问题也要 embedding，才能和历史对话向量比较。
```

---

## 27. 检索结果注入 Prompt

```javascript
const retrieved = await retrieveRelevantConversations(userInput, 2);

const relevantHistory = retrieved
  .map((conv, index) => {
    return `[历史对话 ${index + 1}]\n轮次: ${conv.round}\n${conv.content}`;
  })
  .join('\n\n---\n\n');

const messages = [
  new SystemMessage('你是一个会参考历史对话回答问题的助手。'),
  new HumanMessage(`相关历史对话：\n${relevantHistory}\n\n用户问题：${userInput}`),
];

const response = await model.invoke(messages);
```

这就是 Retrieval Memory 的最终闭环：

```text
检索历史 → 注入上下文 → 生成回答
```

---

## 28. metric_type 选择

| 指标 | 含义 | 适合场景 |
|---|---|---|
| COSINE | 看向量方向 | 文本语义、RAG、长期记忆 |
| L2 | 看空间距离 | 图像、传统机器学习特征 |
| IP | 看点积 | 推荐系统、归一化向量 |
| JACCARD | 看集合重合度 | 标签集合、二值集合 |
| HAMMING | 看二进制位差异 | 哈希、指纹、二值向量 |

当前场景：

```text
对话文本 → Embedding → Milvus → Memory 检索
```

推荐：

```javascript
metric_type: MetricType.COSINE
```

原因：文本 embedding 通常更关注语义方向。

---

## 29. 生产级 Memory 三层架构

```text
第三层：会话管理
  user_id → session_id → messages
  用户画像 / 长期偏好 / 多会话隔离

第二层：上下文管理
  滑动窗口 + 摘要压缩 + RAG 检索 + 结构化记忆

第一层：存储层
  Redis 热数据 + DB 持久化 + 向量数据库
```

每层职责：

| 层级 | 解决什么 |
|---|---|
| 存储层 | 数据放在哪里 |
| 上下文管理层 | 每次塞多少给模型 |
| 会话管理层 | 谁的记忆、哪个会话 |

---

## 30. 生产请求流程

```text
用户请求到达
  ↓
Redis 读取最近 N 轮消息
  ↓
DB 读取用户画像 / 长期偏好
  ↓
向量库检索相关历史片段
  ↓
拼接上下文：
SystemPrompt + 用户画像 + 历史摘要 + 检索结果 + 最近对话 + 当前输入
  ↓
调用 LLM 生成回复
  ↓
同步写 Redis
  ↓
异步落库 PostgreSQL
  ↓
异步向量化写入 Milvus
  ↓
检查是否触发摘要更新
```

关键原则：

```text
主链路要快，抽取、向量化、归档尽量异步化。
```

---

## 31. 技术选型

| 能力 | 推荐方案 |
|---|---|
| 热数据缓存 | Redis |
| 对话归档 | PostgreSQL / MongoDB |
| 向量检索 | Milvus / pgvector / Qdrant |
| 异步任务 | BullMQ / Redis Stream |
| 元数据管理 | PostgreSQL JSONB |
| 消息格式 | LangChain Message 格式 |

轻量起步：

```text
PostgreSQL + pgvector + Redis
```

规模化：

```text
Redis + PostgreSQL + Milvus + BullMQ
```

---

## 32. 最佳实践总结

1. STM 不要无限塞历史，必须做窗口控制
2. 摘要适合旧历史，最近几轮最好保留原文
3. LTM 不要每句话都存，先抽取长期事实
4. 写入 LTM 前要做重要性过滤、去重、冲突检测
5. Retrieval Memory 只召回 Top-K，不要召回太多
6. 文本语义检索优先 COSINE
7. 生产中 Redis 管热数据，数据库管归档，向量库管语义召回
8. 抽取、embedding、归档尽量异步，不阻塞用户响应

---

## 33. 一句话总结

Agent Memory 的本质：

```text
不是让模型真的长脑子，
而是在每次调用前，
把该记住的东西筛出来、压缩好、检索到，
再塞回 Prompt。
```

短期记忆保证当前对话不断片。

长期记忆保证跨会话还能想起来。

生产架构保证记忆系统不会贵、慢、乱、炸。
