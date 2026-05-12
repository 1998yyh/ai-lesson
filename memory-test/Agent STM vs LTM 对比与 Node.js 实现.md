# Agent 中的短期记忆 (STM) vs 长期记忆 (LTM)

## 1. 核心概念对比

| 维度 | 短期记忆 STM | 长期记忆 LTM |
|---|---|---|
| **作用域** | 单次会话 / 单次任务 | 跨会话、跨用户、跨 Agent |
| **存储介质** | 进程内存 / Redis | 向量库（Pinecone/Milvus/PGVector）+ 关系库 |
| **生命周期** | 会话结束即销毁 | 永久持久化 |
| **写入方式** | 每轮自动 append（`messages.push`） | 触发式抽取（事件、事实、偏好） |
| **读取方式** | 整段拼接进 prompt（context） | 语义检索 Top-K 后注入 prompt |
| **容量瓶颈** | 受 LLM context window 限制（如 200K token） | 几乎无上限，靠检索筛选 |
| **典型实现** | `BufferMemory`、`WindowMemory`、`SummaryMemory` | `VectorStoreMemory`、`Mem0`、`Letta/MemGPT` |
| **成本** | 每轮都重传，token 成本线性增长 | 向量检索 + 嵌入成本，可控 |
| **关注点** | 上下文连贯性 | 个性化、知识沉淀、跨会话回忆 |

## 2. 架构示意

```
                    ┌──────────────────────────┐
   User Input ─────►│        Agent Core        │◄─── LLM (Claude/GPT)
                    └────────────┬─────────────┘
                                 │
                  ┌──────────────┼──────────────┐
                  ▼                             ▼
         ┌─────────────────┐          ┌─────────────────────┐
         │   STM (热)      │          │     LTM (冷)        │
         │  ─────────────  │          │  ─────────────────  │
         │  messages[]     │          │  Vector DB          │
         │  滑动窗口/摘要  │          │  embeddings + meta  │
         │  in-memory      │          │  persistent         │
         └─────────────────┘          └─────────────────────┘
            每轮全量带入                  按 query 语义召回
```

## 3. 短期记忆 (STM) — Node.js 实现

三种常见策略：**Buffer（全量）→ Window（滑动窗口）→ Summary（摘要压缩）**。

```javascript
// stm.js
import Anthropic from "@anthropic-ai/sdk";
const client = new Anthropic();

// ============ 策略一：BufferMemory（全量） ============
class BufferMemory {
  constructor() {
    this.messages = [];
  }
  add(role, content) {
    this.messages.push({ role, content });
  }
  get() {
    return this.messages;
  }
  clear() {
    this.messages = [];
  }
}

// ============ 策略二：WindowMemory（滑动窗口，只保留最近 K 轮） ============
class WindowMemory {
  constructor(k = 10) {
    this.k = k;
    this.messages = [];
  }
  add(role, content) {
    this.messages.push({ role, content });
    // 保留最近 2*k 条（一问一答算一轮）
    if (this.messages.length > this.k * 2) {
      this.messages = this.messages.slice(-this.k * 2);
    }
  }
  get() {
    return this.messages;
  }
}

// ============ 策略三：SummaryMemory（摘要压缩，超过阈值则压缩为 summary） ============
class SummaryMemory {
  constructor(threshold = 20) {
    this.threshold = threshold;
    this.summary = "";
    this.recent = []; // 最近未压缩的对话
  }

  async add(role, content) {
    this.recent.push({ role, content });
    if (this.recent.length >= this.threshold) {
      await this._compress();
    }
  }

  async _compress() {
    const dialog = this.recent
      .map((m) => `${m.role}: ${m.content}`)
      .join("\n");
    const resp = await client.messages.create({
      model: "claude-haiku-4-5-20251001",
      max_tokens: 512,
      system: "你是对话摘要器。把以下对话压缩为关键事实和决策，第三人称叙述。",
      messages: [
        {
          role: "user",
          content: `已有摘要：${this.summary || "（无）"}\n\n新对话：\n${dialog}\n\n输出更新后的摘要：`,
        },
      ],
    });
    this.summary = resp.content[0].text;
    this.recent = [];
  }

  get() {
    const msgs = [];
    if (this.summary) {
      msgs.push({
        role: "user",
        content: `[历史对话摘要]\n${this.summary}`,
      });
      msgs.push({ role: "assistant", content: "好的，我已了解历史上下文。" });
    }
    return [...msgs, ...this.recent];
  }
}

// ============ Agent 使用 STM ============
async function chatWithSTM(memory, userInput) {
  memory.add("user", userInput);
  const resp = await client.messages.create({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    system: "你是一个有记忆的助手。",
    messages: memory.get(),
  });
  const reply = resp.content[0].text;
  await memory.add("assistant", reply);
  return reply;
}

// 使用
const stm = new WindowMemory(5);
await chatWithSTM(stm, "我叫小明");
await chatWithSTM(stm, "我叫什么？"); // ✅ 能记住（在窗口内）
```

**STM 的本质**：每次都把历史 messages 数组塞进 LLM 的 `messages` 参数，靠 context window 提供"记忆"幻觉。

---

## 4. 长期记忆 (LTM) — Node.js 实现

LTM 必须解决两个核心问题：**写入什么** 和 **如何检索**。

```javascript
// ltm.js
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai"; // 用于 embedding（也可换 voyage / cohere）
import { ChromaClient } from "chromadb"; // 本地向量库；生产可换 Pinecone/Milvus/PGVector

const claude = new Anthropic();
const openai = new OpenAI();
const chroma = new ChromaClient();

class LongTermMemory {
  constructor(userId) {
    this.userId = userId;
    this.collection = null;
  }

  async init() {
    this.collection = await chroma.getOrCreateCollection({
      name: `ltm_${this.userId}`,
    });
  }

  // ========== 1) 嵌入：文本 → 向量 ==========
  async _embed(text) {
    const resp = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: text,
    });
    return resp.data[0].embedding;
  }

  // ========== 2) 写入：抽取事实 + 入库 ==========
  // 不是把每句话都存，而是从对话中抽取 "值得长期记住的事实"
  async extractAndStore(dialog) {
    const resp = await claude.messages.create({
      model: "claude-haiku-4-5-20251001",
      max_tokens: 512,
      system: `从对话中抽取"长期值得记住的事实"，每条一行 JSON：
{"type": "preference|fact|event|skill", "content": "...", "importance": 1-10}
没有则返回 []`,
      messages: [{ role: "user", content: dialog }],
    });

    const lines = resp.content[0].text
      .split("\n")
      .filter((l) => l.trim().startsWith("{"));

    for (const line of lines) {
      const fact = JSON.parse(line);
      if (fact.importance < 5) continue; // 过滤低价值

      const embedding = await this._embed(fact.content);
      await this.collection.add({
        ids: [`${Date.now()}_${Math.random()}`],
        embeddings: [embedding],
        documents: [fact.content],
        metadatas: [
          {
            type: fact.type,
            importance: fact.importance,
            timestamp: Date.now(),
            userId: this.userId,
          },
        ],
      });
    }
  }

  // ========== 3) 检索：按当前 query 召回相关记忆 ==========
  async recall(query, topK = 5) {
    const queryEmbedding = await this._embed(query);
    const result = await this.collection.query({
      queryEmbeddings: [queryEmbedding],
      nResults: topK,
    });
    return result.documents[0]; // ["事实1", "事实2", ...]
  }

  // ========== 4) 遗忘：按时间衰减 / 重要性删除 ==========
  async forget({ olderThanDays = 90, minImportance = 3 } = {}) {
    const cutoff = Date.now() - olderThanDays * 86400_000;
    const all = await this.collection.get();
    const toDelete = all.metadatas
      .map((m, i) => ({ id: all.ids[i], ...m }))
      .filter((x) => x.timestamp < cutoff && x.importance < minImportance)
      .map((x) => x.id);
    if (toDelete.length) await this.collection.delete({ ids: toDelete });
  }
}

// ============ Agent 同时使用 STM + LTM ============
async function chatWithMemory(stm, ltm, userInput) {
  // 1. 从 LTM 召回相关长期记忆
  const memories = await ltm.recall(userInput, 5);
  const memoryContext =
    memories.length > 0
      ? `[关于该用户的已知信息]\n${memories.map((m) => `- ${m}`).join("\n")}`
      : "";

  // 2. 拼装 prompt：system + LTM + STM + 当前输入
  stm.add("user", userInput);
  const resp = await claude.messages.create({
    model: "claude-sonnet-4-6",
    max_tokens: 1024,
    system: `你是一个有长期记忆的助手。\n\n${memoryContext}`,
    messages: stm.get(),
  });
  const reply = resp.content[0].text;
  stm.add("assistant", reply);

  // 3. 异步抽取本轮对话中的长期事实
  ltm.extractAndStore(`user: ${userInput}\nassistant: ${reply}`).catch(
    console.error,
  );

  return reply;
}

// 使用
const stm = new WindowMemory(10);
const ltm = new LongTermMemory("user_123");
await ltm.init();

// 第一次会话
await chatWithMemory(stm, ltm, "我对花生过敏，每周三晚上要去打羽毛球");

// 数天后，全新会话（STM 已清空），但 LTM 仍记得
const newStm = new WindowMemory(10);
await chatWithMemory(newStm, ltm, "推荐个餐厅");
// → LLM 会基于 LTM 召回的"花生过敏"主动避开含花生菜系
```

---

## 5. 三种记忆类型（LTM 的细分）

成熟 Agent 框架（Letta/MemGPT、Mem0）通常把 LTM 再细分：

| 子类型 | 存什么 | 例子 |
|---|---|---|
| **Episodic 情景记忆** | 具体事件、时间、上下文 | "2026-04-15 用户报告了 bug #123" |
| **Semantic 语义记忆** | 抽象事实、知识、偏好 | "用户对花生过敏" |
| **Procedural 程序记忆** | 操作流程、技能、how-to | "部署流程：先 build → test → push" |

实现上通常是同一套向量库 + `metadata.type` 区分，但**写入抽取的 prompt** 和**检索的过滤条件**不同。

---

## 6. 关键工程权衡

1. **STM 不是越长越好**：context 越长，注意力稀释、首 token 延迟变高、token 成本线性增长。Window/Summary 是必备策略。
2. **LTM 不能每句话都存**：会污染检索结果。必须有"抽取 + 重要性过滤"环节。
3. **检索 ≠ 全文搜索**：纯关键词召回会漏掉语义相近的记忆，向量检索是基线，混合检索（BM25 + 向量 + Rerank）效果更好。
4. **遗忘机制是必需的**：时间衰减、重要性阈值、用户主动删除。
5. **STM ↔ LTM 之间有"沉淀"**：当 STM 被压缩时，重要事实应同步写入 LTM（双写）。
6. **生产可选方案**：直接用 [Mem0](https://github.com/mem0ai/mem0)（封装好的 LTM 层）或 [Letta](https://github.com/letta-ai/letta)（带 OS 风格的内存管理）。
