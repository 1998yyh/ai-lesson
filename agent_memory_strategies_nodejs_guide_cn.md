# Agent Memory 主流策略总结（Node.js 工程版）

> 适用于：AI Agent / Coding Agent / ChatBot / Autonomous Agent / Multi-Agent System
>
> 技术栈：Node.js / LangChain.js / 通义千问 (DashScope)

## 一、什么是 Agent Memory

Agent 的 Memory 不是简单的"聊天记录"，而是**注意力管理系统**——核心不是"记住多少"，而是"什么时候想起什么"。

现代 Agent Memory 负责管理：当前上下文、长期知识、用户偏好、历史任务、Tool 使用经验、失败反思、项目状态。

## 二、5 大主流 Memory 策略概览

| Memory 类型 | 核心作用 | 适用场景 | 主流程度 |
|---|---|---|---|
| Sliding Window | 短期上下文，只保留最近 N 条 | 所有 Agent 的基础层 | ⭐⭐⭐⭐⭐ |
| Summary Memory | 压缩旧对话为摘要，降低 Token | 长对话、多轮交互 | ⭐⭐⭐⭐⭐ |
| Retrieval Memory (RAG) | 向量化 + 相似度召回 | 长期记忆、跨 Session | ⭐⭐⭐⭐⭐ |
| Hierarchical Memory | 分层管理（工作/任务/长期） | 大型自主 Agent | ⭐⭐⭐⭐ |
| Reflection Memory | 从成功/失败中提炼经验 | Coding Agent、Research Agent | ⭐⭐⭐⭐ |

## 三、Sliding Window（滑动窗口）

**核心思想**：只保留最近 N 条消息，更早的直接丢弃。

- 优点：实现简单、推理稳定、Token 可控
- 缺点：无长期记忆、无法跨 Session

```javascript
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, AIMessage, SystemMessage } from "@langchain/core/messages";

/**
 * 滑动窗口记忆 —— 最基础的 Memory 策略
 * 原理：维护一个固定长度的消息数组，超出时从头部移除最早的消息
 * 类比：就像你的手机只能显示最近 N 条微信消息，更早的需要往上翻（但这里直接丢了）
 */
class SlidingWindowMemory {
  constructor(limit = 10) {
    this.limit = limit;
    this.messages = [];
  }

  addMessage(message) {
    this.messages.push(message);
    // 超出窗口大小时，移除最早的消息（FIFO 队列）
    if (this.messages.length > this.limit) {
      this.messages.shift();
    }
  }

  getMessages() {
    return [...this.messages];
  }

  clear() {
    this.messages = [];
  }
}

// 使用示例：配合 LangChain ChatModel
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  configuration: { baseURL: process.env.DASHSCOPE_BASE_URL },
  apiKey: process.env.DASHSCOPE_API_KEY,
});

const memory = new SlidingWindowMemory(6); // 只保留最近 6 条

// 模拟多轮对话
memory.addMessage(new HumanMessage("我叫张三"));
memory.addMessage(new AIMessage("你好张三！有什么可以帮你的？"));
memory.addMessage(new HumanMessage("我喜欢用 React"));
memory.addMessage(new AIMessage("React 是个好框架！"));
memory.addMessage(new HumanMessage("帮我写个 Todo 组件"));

// 把窗口内消息直接喂给 LLM
const response = await model.invoke([
  new SystemMessage("你是一个前端助手"),
  ...memory.getMessages(),
]);
```

## 四、Summary Memory（摘要记忆）

**核心思想**：当对话过长时，用 LLM 把旧对话压缩成摘要，新对话 = 摘要 + 最近几条。

- 优点：大幅降低 Token、保留长期上下文
- 缺点：Summary Drift（摘要漂移）、信息有损

```javascript
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, AIMessage, SystemMessage } from "@langchain/core/messages";

/**
 * 摘要记忆 —— 用 LLM 压缩历史对话
 * 原理：当消息数超过阈值时，把旧消息发给 LLM 做摘要，摘要替代原始消息
 * 好处：一段 50 轮的对话可能只需要 3 句话的摘要 + 最近 5 条消息
 * 
 * 工业界做法（ChatGPT 就是这么干的）：
 * - 前台保留最近 5-10 条原始消息
 * - 更早的内容由 LLM 生成摘要
 * - 每次推理时：SystemPrompt + 摘要 + 最近消息
 */
class SummaryMemory {
  constructor(model, threshold = 10) {
    this.model = model;         // 用于生成摘要的 LLM
    this.threshold = threshold; // 触发摘要的消息数阈值
    this.summary = "";          // 累积摘要
    this.messages = [];         // 当前未摘要的消息
  }

  addMessage(message) {
    this.messages.push(message);
  }

  /**
   * 检查是否需要压缩，需要则调用 LLM 生成摘要
   * 压缩策略：保留最近 4 条，其余全部压缩进 summary
   */
  async compressIfNeeded() {
    if (this.messages.length <= this.threshold) return;

    const toCompress = this.messages.slice(0, -4);
    const toKeep = this.messages.slice(-4);

    // 把要压缩的消息格式化为文本
    const conversationText = toCompress
      .map(m => `${m._getType()}: ${m.content}`)
      .join("\n");

    // 用 LLM 生成摘要（这里就是调通义千问做总结）
    const summaryResponse = await this.model.invoke([
      new SystemMessage(
        "请将以下对话压缩为简洁摘要，保留关键信息（用户偏好、重要决策、待办事项）："
      ),
      new HumanMessage(
        `已有摘要：${this.summary || "无"}\n\n新对话：\n${conversationText}`
      ),
    ]);

    this.summary = summaryResponse.content;
    this.messages = toKeep;
  }

  /**
   * 获取完整上下文：摘要 + 最近消息
   * 这就是最终喂给 LLM 的消息列表
   */
  getContext() {
    const context = [];
    if (this.summary) {
      context.push(new SystemMessage(`历史对话摘要：${this.summary}`));
    }
    context.push(...this.messages);
    return context;
  }
}
```

## 五、Retrieval Memory（RAG 记忆）

**核心思想**：不把所有记忆塞进 Prompt，而是根据当前 Query 检索相关记忆注入。这是当前最主流的长期记忆方案。

- 优点：支持长期记忆、跨 Session、Token 成本低、可扩展到超大规模
- 缺点：依赖 Embedding 质量、检索可能遗漏

```javascript
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { Document } from "@langchain/core/documents";

/**
 * RAG 记忆 —— 向量检索式长期记忆
 * 原理：
 *   1. 把重要的记忆文本转成向量（Embedding）存入向量库
 *   2. 用户提问时，把问题也转成向量
 *   3. 通过余弦相似度找到最相关的 Top-K 条记忆
 *   4. 把召回的记忆注入 Prompt
 * 
 * 这就是 Cursor 的 Project Memory 和 Claude 的 Memory 功能背后的核心原理
 */

// 初始化 Embedding 模型（通义千问的向量模型）
const embeddings = new OpenAIEmbeddings({
  modelName: process.env.EMBEDDINGS_MODEL_NAME, // text-embedding-v3
  configuration: { baseURL: process.env.DASHSCOPE_BASE_URL },
  apiKey: process.env.DASHSCOPE_API_KEY,
});

// 创建内存向量库（生产环境用 Pinecone/Milvus/pgvector）
const vectorStore = await MemoryVectorStore.fromDocuments([], embeddings);

// 存入长期记忆（比如用户偏好、项目信息、历史经验）
const memories = [
  new Document({ pageContent: "用户偏好：喜欢 TypeScript，讨厌 any 类型" }),
  new Document({ pageContent: "项目规范：使用 ESLint + Prettier，缩进 2 空格" }),
  new Document({ pageContent: "历史经验：上次部署失败是因为 Node 版本不匹配" }),
  new Document({ pageContent: "用户角色：3 年经验的前端工程师，正在学 Rust" }),
  new Document({ pageContent: "项目技术栈：Vue 3 + Vite + Pinia + TypeScript" }),
];
await vectorStore.addDocuments(memories);

// 检索：根据当前问题召回相关记忆
const retriever = vectorStore.asRetriever({ k: 2 });
const relevantMemories = await retriever.invoke("帮我配置 ESLint");
// 结果：会召回"项目规范"和"用户偏好"两条最相关的记忆

// 把召回的记忆注入到 Prompt 中
const memoryContext = relevantMemories
  .map(doc => doc.pageContent)
  .join("\n");

console.log("召回的记忆：\n", memoryContext);
```

**工业界主流向量库对比**：

| 向量库 | 特点 | 适用场景 |
|---|---|---|
| Pinecone | SaaS、免运维、按量付费 | 快速上线、不想管基础设施 |
| Milvus | 高性能、分布式、开源 | 大规模生产环境 |
| pgvector | PostgreSQL 扩展、SQL 生态 | 已有 PG 的团队 |
| Chroma | 本地开发友好、API 简单 | 原型开发、学习 |
| Weaviate | Graph + Vector 混合查询 | 需要结构化 + 语义混合检索 |

## 六、Hierarchical Memory（分层记忆）

**核心思想**：大型 Agent 不可能把所有记忆放一个池子，必须分层管理，不同层有不同生命周期和访问速度。

| 层级 | 内容 | 生命周期 | 类比 |
|---|---|---|---|
| Working Memory | 当前对话上下文 | 分钟级 | CPU 寄存器 |
| Task Memory | 当前任务相关信息 | 天/周 | 内存 RAM |
| Long-term Memory | 用户偏好、项目知识 | 月/年 | 硬盘 SSD |

```javascript
/**
 * 分层记忆系统 —— 仿人脑的三级记忆架构
 * 
 * 为什么要分层？
 * - Working Memory：当前对话，读写最快，但容量最小（就是滑动窗口）
 * - Task Memory：当前任务上下文，任务结束后可归档或清理
 * - Long-term Memory：跨任务的持久知识，用 RAG 召回
 * 
 * 真实产品参考：
 * - Cursor = Working(当前文件) + Task(项目上下文) + Long-term(.cursorrules)
 * - Devin = Working(当前步骤) + Task(任务 Plan) + Long-term(历史经验库)
 */
class HierarchicalMemory {
  constructor(vectorStore) {
    // L1: 工作记忆 —— 滑动窗口，容量小但读写即时
    this.working = new SlidingWindowMemory(10);
    // L2: 任务记忆 —— 按 taskId 隔离，任务完成后可归档
    this.tasks = new Map();
    // L3: 长期记忆 —— 向量库，通过检索召回
    this.longTerm = vectorStore;
  }

  /** 写入工作记忆（每条消息都进） */
  addToWorking(message) {
    this.working.addMessage(message);
  }

  /** 写入任务记忆（与特定任务关联） */
  addToTask(taskId, info) {
    if (!this.tasks.has(taskId)) {
      this.tasks.set(taskId, []);
    }
    this.tasks.get(taskId).push({
      content: info,
      timestamp: Date.now(),
    });
  }

  /** 写入长期记忆（重要信息持久化） */
  async addToLongTerm(text, metadata = {}) {
    await this.longTerm.addDocuments([
      new Document({ pageContent: text, metadata }),
    ]);
  }

  /** 组装完整上下文：三层记忆按需组合 */
  async getContext(query, taskId) {
    // L3: 根据当前问题从长期记忆中召回相关内容
    const recalled = await this.longTerm
      .asRetriever({ k: 3 })
      .invoke(query);

    return {
      working: this.working.getMessages(),
      task: this.tasks.get(taskId) || [],
      longTerm: recalled.map(d => d.pageContent),
    };
  }

  /** 任务完成后，提炼有价值的信息存入长期记忆 */
  async archiveTask(taskId, summary) {
    await this.addToLongTerm(
      `[任务归档] ${summary}`,
      { taskId, archivedAt: Date.now() }
    );
    this.tasks.delete(taskId);
  }
}
```

## 七、Reflection Memory（反思记忆）

**核心思想**：Agent 不只记录发生了什么，还要总结经验教训。让 Agent "越做越聪明"。

```javascript
/**
 * 反思记忆 —— Agent 的"经验积累"系统
 * 
 * 工作流程：
 *   执行动作 → 观察结果（成功/失败）→ LLM 生成反思 → 存入长期记忆
 * 
 * 真实价值：
 * - Coding Agent：记住"上次用 any 被 reviewer 打回来了，以后用泛型"
 * - Research Agent：记住"arXiv 搜索比 Google Scholar 找 AI 论文更快"
 * - 部署 Agent：记住"这个项目必须先 build 再 deploy，不能跳步骤"
 */
class ReflectionMemory {
  constructor(model, vectorStore) {
    this.model = model;
    this.vectorStore = vectorStore;
  }

  /**
   * 对一次行动的结果进行反思
   * @param action - 执行了什么动作
   * @param result - 结果是什么（成功/失败 + 详情）
   */
  async reflect(action, result) {
    const prompt = `你是一个善于总结经验的 AI Agent。请根据以下行动结果，提炼出一条简洁的经验教训。

行动：${action}
结果：${result.success ? "成功" : "失败"}
详情：${result.detail}

请用一句话总结经验（格式：当...时，应该...，因为...）：`;

    const response = await this.model.invoke([
      new HumanMessage(prompt),
    ]);

    const insight = response.content;

    // 把经验存入长期记忆（向量化后可被未来的相似场景召回）
    await this.vectorStore.addDocuments([
      new Document({
        pageContent: insight,
        metadata: {
          type: "reflection",
          action,
          success: result.success,
          timestamp: Date.now(),
        },
      }),
    ]);

    return insight;
  }
}

// 使用示例
// const insight = await reflectionMemory.reflect(
//   "直接 npm install 不指定版本",
//   { success: false, detail: "安装了 breaking change 的大版本，导致构建失败" }
// );
// 生成经验："当安装依赖时，应该锁定主版本号，因为不指定版本可能引入破坏性更新"
```

## 八、配套机制：重要性评分 + 遗忘策略

### 重要性评分

不是所有信息都值得长期保存。"谢谢" 没价值，"用户喜欢 TypeScript" 很重要。

```javascript
/**
 * 重要性评分 —— 决定哪些记忆值得保留
 * 
 * 评分维度（可用 LLM 打分，也可规则打分）：
 * - 用户偏好/决策 → 高分
 * - 纯寒暄/确认 → 低分
 * - 错误经验 → 高分
 * - 重复信息 → 低分
 */
async function scoreImportance(model, content) {
  const response = await model.invoke([
    new SystemMessage(
      "给以下内容的重要性打分（1-10），只返回数字。" +
      "评分标准：用户偏好=8-10，技术决策=7-9，一般对话=3-5，纯寒暄=1-2"
    ),
    new HumanMessage(content),
  ]);
  return parseInt(response.content) || 5;
}

// scoreImportance(model, "谢谢")          → 1
// scoreImportance(model, "用户偏好 TS")    → 9
// scoreImportance(model, "部署要用 pnpm") → 8
```

### 遗忘策略

高级 Memory 系统的重点不是"怎么记"，而是"怎么忘"。

| 策略 | 说明 | 适用场景 |
|---|---|---|
| TTL（过期删除） | 到期自动清理 | 临时上下文、会话信息 |
| LRU（最近最少使用） | 长期未访问的优先删除 | 容量有限的缓存 |
| Importance Threshold | 低于阈值的删除 | 配合重要性评分使用 |
| Semantic Compression | 合并相似记忆为一条 | 避免重复记忆膨胀 |

```javascript
/**
 * 带 TTL + 重要性的遗忘机制
 * 规则：低重要性的记忆更快过期，高重要性的保留更久
 */
class ForgettingMemory {
  constructor() {
    this.memories = [];
  }

  add(content, importance) {
    // 重要性越高，TTL 越长（重要记忆保留 30 天，不重要的只保留 1 天）
    const ttlMs = importance * 3 * 24 * 60 * 60 * 1000; // importance × 3天
    this.memories.push({
      content,
      importance,
      createdAt: Date.now(),
      expiresAt: Date.now() + ttlMs,
    });
  }

  /** 清理过期记忆 */
  cleanup() {
    const now = Date.now();
    this.memories = this.memories.filter(m => now < m.expiresAt);
  }

  /** 获取存活的记忆，按重要性排序 */
  getActive(topK = 5) {
    this.cleanup();
    return this.memories
      .sort((a, b) => b.importance - a.importance)
      .slice(0, topK);
  }
}
```

## 九、完整 Agent Memory Pipeline

现实工业界不会只用一种策略，而是组合使用：

```text
用户输入
  ↓
Working Memory（写入当前消息）
  ↓
Retrieval（从长期记忆中召回相关内容）
  ↓
组装 Prompt = SystemPrompt + 摘要 + 召回记忆 + 最近消息
  ↓
LLM 推理 → 生成回复
  ↓
Reflection（对结果反思，提炼经验）
  ↓
Importance Scoring（评估是否值得长期保存）
  ↓
Memory Update（高分入长期库，低分留窗口自然淘汰）
```

```javascript
import "dotenv/config";
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { Document } from "@langchain/core/documents";
import { HumanMessage, AIMessage, SystemMessage } from "@langchain/core/messages";

/**
 * 完整的 Agent Memory 系统 —— 组合所有策略
 * 
 * 这是一个生产级 Agent 的记忆架构示例：
 * - 短期：Sliding Window 保持对话流畅
 * - 中期：Summary 压缩长对话
 * - 长期：Vector Store 检索相关记忆
 * - 反思：从结果中学习经验
 * - 遗忘：自动清理低价值信息
 */
class AgentMemorySystem {
  constructor() {
    this.model = new ChatOpenAI({
      modelName: process.env.MODEL_NAME,
      configuration: { baseURL: process.env.DASHSCOPE_BASE_URL },
      apiKey: process.env.DASHSCOPE_API_KEY,
    });

    this.embeddings = new OpenAIEmbeddings({
      modelName: process.env.EMBEDDINGS_MODEL_NAME,
      configuration: { baseURL: process.env.DASHSCOPE_BASE_URL },
      apiKey: process.env.DASHSCOPE_API_KEY,
    });

    this.window = new SlidingWindowMemory(8);
    this.summary = "";
    this.vectorStore = null; // 需要 async init
  }

  async init() {
    this.vectorStore = await MemoryVectorStore.fromDocuments([], this.embeddings);
  }

  async chat(userInput) {
    // 1. 写入短期记忆
    this.window.addMessage(new HumanMessage(userInput));

    // 2. 从长期记忆召回相关内容
    const recalled = await this.vectorStore
      .asRetriever({ k: 3 })
      .invoke(userInput);
    const memoryContext = recalled.map(d => d.pageContent).join("\n");

    // 3. 组装完整 Prompt
    const messages = [
      new SystemMessage(
        `你是一个有记忆的 AI 助手。\n\n历史摘要：${this.summary || "无"}\n\n相关记忆：\n${memoryContext || "无"}`
      ),
      ...this.window.getMessages(),
    ];

    // 4. LLM 推理
    const response = await this.model.invoke(messages);

    // 5. 写入短期记忆
    this.window.addMessage(new AIMessage(response.content));

    return response.content;
  }
}
```

## 十、工业界主流产品的 Memory 方案

| 产品 | Memory 策略 | 特点 |
|---|---|---|
| ChatGPT | Window + Summary + Memory 功能 | 用户可手动管理长期记忆 |
| Claude | Long Context + Summary | 超长上下文窗口减少对摘要的依赖 |
| Cursor | RAG + Project Memory + .cursorrules | 以代码库为中心的记忆 |
| Devin | Hierarchical + Reflection + Task Graph | 自主编程 Agent，任务级记忆 |
| LangGraph | Stateful Graph + Checkpointing | 可回溯的状态化记忆 |

## 十一、工程实践建议

### 小型 Agent（ChatBot、简单助手）

```text
Sliding Window + Summary
```

已能满足大部分需求，实现成本低。

### 中型 Agent（Coding 助手、客服系统）

```text
Working Memory + Vector Retrieval + Importance Score
```

支持跨 Session 的个性化体验。

### 大型 Autonomous Agent（Devin 类）

```text
Hierarchical Memory + Reflection + Semantic Compression + Task Graph + Forgetting Strategy
```

完整的记忆生命周期管理。

---

**核心结论**：Memory 系统的本质是**注意力管理系统**。设计时永远问自己：在这个时刻，Agent 最需要想起什么？
