# Agent 记忆机制总结

## 1. STM vs LTM

| 维度 | 短期记忆 STM | 长期记忆 LTM |
|---|---|---|
| 作用域 | 单次会话 | 跨会话、跨用户 |
| 存储 | 进程内存 / Redis | 向量库 + 关系库 |
| 写入 | 每轮自动 append | 触发式抽取 |
| 读取 | 整段拼进 prompt | 语义检索 Top-K 注入 |
| 瓶颈 | LLM context window | 几乎无上限，靠检索筛选 |
| 关注点 | 上下文连贯 | 个性化、知识沉淀 |

**STM 本质**：每轮把 `messages[]` 全量塞进 LLM 的 context。
**LTM 本质**：抽取事实 → 嵌入 → 持久化 → 按 query 召回 → 注入 prompt。

---

## 2. LTM 写入流水线

```
对话 →[抽取]→ 候选事实 →[过滤]→ UPSERT
                              ↑
        定时任务 →[遗忘]→ 淘汰低价值
                              ↓
        召回 →[强化]→ 回写访问计数
```

### 2.1 抽取（Extract）

让小模型当"记忆抽取器"，用 **Tool Use 强约束输出 schema**（比裸 prompt 让模型吐 JSON 稳得多）。

- **抽什么**：身份、偏好、长期事实、不可逆决策、用户明说"记住"的话
- **不抽什么**：当下任务状态、能从代码/git 推出来的、一次性疑问、LLM 自己的回答
- **何时抽**：每 N 轮 / 累计 token / 用户出现"记住"等强信号词 / 会话结束

```javascript
const EXTRACT_TOOL = {
  name: "save_memory",
  input_schema: {
    type: "object",
    properties: {
      memories: {
        type: "array",
        items: {
          type: "object",
          properties: {
            type: { enum: ["semantic", "episodic", "procedural"] },
            content: { type: "string", description: "第三人称、自包含" },
            subject: { type: "string", description: "user / project / file:xxx" },
            importance: { type: "integer", minimum: 1, maximum: 10 },
            ttl_days: { type: "integer" },
          },
          required: ["type", "content", "subject", "importance", "ttl_days"],
        },
      },
    },
  },
};

const resp = await claude.messages.create({
  model: "claude-haiku-4-5-20251001",
  tools: [EXTRACT_TOOL],
  tool_choice: { type: "tool", name: "save_memory" },
  system: EXTRACT_PROMPT, // 含打分锚点
  messages: [{ role: "user", content: dialog }],
});
const memories = resp.content.find(c => c.type === "tool_use").input.memories;
```

### 2.2 importance 从哪来

**抽取时让 LLM 一起打的分**，prompt 里给打分锚点当标尺：

| 分数 | 含义 | 例子 |
|---|---|---|
| 9–10 | 身份、不可逆决策、安全合规 | 对花生过敏、已上线灰度 |
| 7–8 | 长期偏好、技术选型 | 项目用 PostgreSQL |
| 5–6 | 一般事实、近期目标 | 在做 v2 重构 |
| 3–4 | 临时上下文 | 今天加班 |
| 1–2 | 闲聊寒暄 | — |

**打分信号**：用户语气（"记住/以后都"→ 8+）、事实类型（身份高、状态低）、时间指向（永久 > 阶段性）。

工程上还会叠启发式：检测"记住"强行 +2；用户在召回时点"没用"就 -3；或者每次被召回 +0.1，长期没用 -0.05，让分数自我校准。

### 2.3 过滤（Filter）—— 写入前四道闸

1. **重要性阈值**：importance < 5 直接丢
2. **语义去重**：新事实 embedding 查 Top-1，相似度 ≥ 0.92（技术场景）走 UPDATE 不走 INSERT
3. **冲突检测**：同 subject 召回若干旧记忆，让 LLM 判断是否矛盾；冲突时低重要性覆盖、高重要性抛给用户
4. **主体隔离**：去重和冲突必须按 `subject` 分片，否则跨用户误判

```javascript
async function smartUpsert(collection, mem, embed) {
  if (mem.importance < 5) return;                  // ① 阈值
  const conflict = await detectConflict(mem);      // ② 冲突
  if (conflict) await collection.delete({ ids: [conflict.oldId] });
  const dedup = await findSimilar(mem, 0.92);      // ③ 去重
  if (dedup) return collection.update({ ids: [dedup.id], metadatas: [...] });
  await collection.add({                            // ④ 插入
    ids: [genId()],
    embeddings: [await embed(mem.content)],
    documents: [mem.content],
    metadatas: [{ ...mem, created_at: Date.now(), access_count: 0 }],
  });
}
```

### 2.4 遗忘（Forget）—— 仿艾宾浩斯曲线

**没用的衰减，常用的强化。**

```javascript
function score(meta, now = Date.now()) {
  const idle = (now - meta.last_accessed) / 86400_000;
  const recency  = Math.exp(-idle / 30);            // 半衰期 30 天
  const freq     = Math.log(1 + meta.access_count);
  const imp      = meta.importance / 10;
  return imp * 0.5 + recency * 0.3 + freq * 0.2;
}
```

四种淘汰触发器（定时跑）：
- **硬 TTL**：超过 ttl_days 直接删
- **低分清理**：score < 0.15 删
- **容量裁剪**：超过上限按 score 排序删末尾
- **用户主动**："忘掉关于 X 的事" → 按相似度删

**强化机制**：每次召回命中的记忆，回写 `last_accessed` 和 `access_count++`，让活跃记忆自然存活。

---

## 3. 关键工程经验

1. 抽取/写入做成**异步队列**（BullMQ / Redis Stream），不阻塞主对话
2. 去重阈值**按领域调**：技术 0.92，闲聊 0.85
3. 冲突检测必须**按 subject 分片**
4. 删除前先写 `forgotten_log` 留 30 天**兜底**
5. 永远保留**原始对话归档**，召回质量出问题可重新抽取
6. 生产组合：PostgreSQL（元数据）+ pgvector（向量）+ Redis（召回缓存）+ BullMQ（抽取队列）
7. 现成轮子：[mem0](https://github.com/mem0ai/mem0)、[letta](https://github.com/letta-ai/letta)、[zep](https://github.com/getzep/zep)
