# Milvus 向量数据库 CRUD + RAG 完整教程

> 基于 LangChain.js + 通义千问（DashScope）+ Milvus 向量数据库

---

## 一、模块概述

本模块通过一个「AI 日记助手」的业务场景，演示如何使用 **Milvus 向量数据库** 完成向量数据的增删改查（CRUD），并在此基础上构建完整的 RAG（检索增强生成）系统。

### 文件清单

| 文件 | 主题 | 难度 | 学习顺序 |
|------|------|------|----------|
| `src/insert.mjs` | 连接 Milvus + 建表 + 建索引 + 批量插入 | ⭐⭐ | 第 1 步 |
| `src/query.mjs` | 向量相似度检索 | ⭐ | 第 2 步 |
| `src/update.mjs` | Upsert 更新机制 | ⭐ | 第 3 步 |
| `src/delete.mjs` | 三种删除方式 | ⭐ | 第 4 步 |
| `src/rag.mjs` | 完整 RAG 流程（检索→增强→生成） | ⭐⭐⭐ | 第 5 步 |

### 与 rag-test 模块的关系

| 对比项 | rag-test（内存向量库） | milvus-test（Milvus） |
|--------|------------------------|----------------------|
| 存储方式 | 内存（进程退出即丢） | 持久化到磁盘 |
| 数据规模 | 千级 | 亿级 |
| 适用场景 | 学习/原型验证 | 生产环境 |
| 部署要求 | 无 | 需要 Milvus 服务 |
| 索引支持 | 无（暴力搜索） | IVF_FLAT / HNSW / DiskANN 等 |

---

## 二、环境准备

### 2.1 安装 Milvus（Docker 方式）

```bash
# 下载 docker-compose 配置
wget https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -O docker-compose.yml

# 启动 Milvus（会同时启动 etcd + minio）
docker compose up -d

# 验证服务是否正常
docker compose ps
```

启动后会有三个容器：
- **milvus-standalone**：核心向量数据库服务，端口 `19530`
- **minio**：对象存储（存储向量数据文件）
- **etcd**：元数据存储（存储 Schema、索引信息等）

### 2.2 环境变量配置

根目录 `.env` 文件中需要：

```env
DASHSCOPE_API_KEY=sk-xxx          # 通义千问 API 密钥
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDINGS_MODEL_NAME=text-embedding-v3  # 向量模型
MODEL_NAME=qwen-plus              # 聊天模型（仅 rag.mjs 使用）
```

### 2.3 依赖安装

```bash
pnpm install
```

核心依赖：
- `@zilliz/milvus2-sdk-node` — Milvus 官方 Node.js SDK
- `@langchain/openai` — LLM + Embedding 调用
- `dotenv` — 环境变量加载

---

## 三、核心概念

### 3.1 Milvus 是什么？

Milvus 是一个开源的**企业级向量数据库**，专门为 AI 应用设计：
- 支持十亿级向量的毫秒级检索
- 支持多种索引算法（IVF、HNSW、DiskANN 等）
- 支持混合搜索（向量 + 标量过滤）
- 支持分布式部署和水平扩展

### 3.2 关键术语

| 术语 | 对应关系型数据库 | 说明 |
|------|-----------------|------|
| Collection | Table（表） | 数据的容器，有固定 Schema |
| Field | Column（列） | 字段定义：名称 + 类型 + 约束 |
| Document/Entity | Row（行） | 一条数据记录 |
| Index | Index（索引） | 向量的加速检索结构 |
| Metric | - | 向量距离的计算方式 |
| Load | - | 把 Collection 加载到内存（查询前必须做） |

### 3.3 Embedding（向量嵌入）

将人类可读的文本转换为机器可计算的浮点数数组（向量）：

```
"今天天气很好" → [0.023, -0.156, 0.891, ..., 0.045]  (1024个数字)
```

**核心原理**：语义相近的文本，转出的向量在高维空间中距离更近。

### 3.4 向量索引类型

| 索引类型 | 原理 | 特点 | 适用场景 |
|----------|------|------|----------|
| **IVF_FLAT** | 先聚类再搜索 | 精度高、内存占用大 | 中小规模（<100万）|
| **HNSW** | 分层可导航小世界图 | 速度快、内存占用最大 | 需要极低延迟 |
| **DiskANN** | 基于磁盘的近似搜索 | 内存占用小 | 超大规模（亿级）|
| **FLAT** | 暴力搜索 | 100% 精确 | 万级以下小数据集 |

### 3.5 距离度量方式

| 度量方式 | 说明 | 值域 | 文本场景适用性 |
|----------|------|------|---------------|
| **COSINE** | 余弦相似度 | [0, 1]，1=完全相同 | ⭐⭐⭐ 首选 |
| **L2** | 欧氏距离 | [0, +∞]，0=完全相同 | ⭐⭐ |
| **IP** | 内积 | 越大越相似 | ⭐ 需要归一化 |

**为什么文本场景首选 COSINE？**
余弦相似度只关注向量的方向，不关注长度。一段话说得长还是短，不影响语义方向的判断。

---

## 四、Insert — 数据插入

### 4.1 完整流程

```
连接 Milvus → 创建 Collection（定义 Schema）→ 创建 Index → 加载到内存 → 生成 Embedding → 批量插入
```

### 4.2 Schema 设计

```javascript
fields: [
  { name: 'id',      data_type: DataType.VarChar,     max_length: 50, is_primary_key: true },
  { name: 'vector',  data_type: DataType.FloatVector, dim: 1024 },
  { name: 'content', data_type: DataType.VarChar,     max_length: 5000 },
  { name: 'date',    data_type: DataType.VarChar,     max_length: 50 },
  { name: 'mood',    data_type: DataType.VarChar,     max_length: 50 },
  { name: 'tags',    data_type: DataType.Array,       element_type: DataType.VarChar, max_capacity: 10, max_length: 50 },
]
```

**要点：**
- 必须有且仅有**一个主键**字段
- 必须有**至少一个向量**字段
- 标量字段（content, date, mood, tags）可用于过滤查询
- Array 类型展示了 Milvus 对复杂类型的支持

### 4.3 创建索引

```javascript
await client.createIndex({
  collection_name: 'ai_diary',
  field_name: 'vector',
  index_type: IndexType.IVF_FLAT,   // 倒排索引
  metric_type: MetricType.COSINE,   // 余弦相似度
  params: { nlist: 1024 },          // 聚类中心数量
});
```

**IVF_FLAT 原理**：
1. 用 K-Means 算法把所有向量聚成 `nlist`（1024）个簇
2. 查询时先找最近的几个簇（nprobe 个）
3. 只在这几个簇内做精确搜索
4. 大幅减少计算量，代价是可能遗漏跨簇的相似向量

### 4.4 关键代码

```javascript
// 并行生成 5 条 Embedding
const diaryData = await Promise.all(
  diaryEntries.map(async (diary) => ({
    ...diary,
    vector: await getEmbedding(diary.content),
  }))
);

// 批量插入
const insertResult = await client.insert({
  collection_name: COLLECTION_NAME,
  data: diaryData,
});
```

### 运行命令

```bash
node milvus-test/src/insert.mjs
```

---

## 五、Query — 向量检索

### 5.1 检索流程

```
用户提问 → Embedding → 向量 → Milvus search() → Top-K 最相似结果
```

### 5.2 核心代码

```javascript
// 把查询文本转成向量（必须用和插入时相同的 Embedding 模型！）
const queryVector = await getEmbedding('我想看看关于户外活动的日记');

// 在 Milvus 中搜索
const searchResult = await client.search({
  collection_name: COLLECTION_NAME,
  vector: queryVector,
  limit: 2,                         // 返回 Top-2
  metric_type: MetricType.COSINE,   // 余弦相似度
  output_fields: ['id', 'content', 'date', 'mood', 'tags'],
});
```

### 5.3 重要原则

> **写入和查询必须使用同一个 Embedding 模型！**

如果插入时用 `text-embedding-v3`，查询时用 `text-embedding-v2`，即使是相同文本也会得到不同的向量，导致检索结果完全不准确。

### 运行命令

```bash
node milvus-test/src/query.mjs
```

---

## 六、Update — 数据更新

### 6.1 Upsert 机制

Milvus **没有** SQL 风格的 `UPDATE` 语句。更新通过 **upsert**（insert or update）实现：
- 主键已存在 → 覆盖（更新）
- 主键不存在 → 插入（新增）

### 6.2 为什么更新必须重新生成向量？

```
内容变化："天气好" → "下了一天雨"
   ↓ 
向量必须重算：旧向量代表"天气好"的语义，新内容的语义完全不同
   ↓
如果不更新向量 → 用"下雨"搜索时，找不到这条修改后的日记
```

### 6.3 核心代码

```javascript
// 1. 重新生成 Embedding（内容变了，向量也要跟着变）
const vector = await getEmbedding(updatedContent.content);

// 2. Upsert：相同主键 → 覆盖旧记录
await client.upsert({
  collection_name: COLLECTION_NAME,
  data: [{ ...updatedContent, vector }],
});
```

### 运行命令

```bash
node milvus-test/src/update.mjs
```

---

## 七、Delete — 数据删除

### 7.1 三种删除方式

| 方式 | filter 表达式 | 场景 |
|------|--------------|------|
| 按主键删除 | `id == "diary_005"` | 删除单条 |
| 批量删除 | `id in ["diary_002", "diary_003"]` | 勾选多条删除 |
| 条件删除 | `mood == "sad"` | 按业务规则清理 |

### 7.2 Milvus 删除机制

Milvus 采用**标记删除**（逻辑删除）策略：
1. 删除时只是给数据打上 `deleted` 标记
2. 查询时自动过滤掉被标记的数据
3. 物理删除发生在后台的 **compaction**（压缩）过程中
4. 这种设计保证了高并发场景下的性能和数据一致性

### 7.3 Filter 表达式语法

```python
# 等值匹配
id == "diary_001"

# IN 查询（批量）
id in ["diary_001", "diary_002", "diary_003"]

# 条件匹配
mood == "sad"
date >= "2026-01-12"

# 组合条件
mood == "sad" and date >= "2026-01-10"
```

### 运行命令

```bash
node milvus-test/src/delete.mjs
```

---

## 八、RAG — 检索增强生成

### 8.1 什么是 RAG？

RAG（Retrieval-Augmented Generation）= 检索 + 增强 + 生成

**核心思想**：LLM 不知道你的私有数据（日记内容），但可以先从向量数据库中检索出相关内容，塞进 Prompt 作为上下文，让 LLM "看到" 这些数据后再回答。

### 8.2 三步流程

```
┌─────────────────────────────────────────────────────────────┐
│                    RAG 完整流程                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  用户问题: "最近做了什么开心的事？"                            │
│     │                                                       │
│     ▼                                                       │
│  ① Retrieve（检索）                                         │
│     问题 → Embedding → Milvus 搜索 → Top-K 相关日记          │
│     │                                                       │
│     ▼                                                       │
│  ② Augment（增强）                                          │
│     将检索到的日记格式化为上下文，拼接到 Prompt 中              │
│     │                                                       │
│     ▼                                                       │
│  ③ Generate（生成）                                         │
│     LLM 根据上下文生成温暖贴心的回答                          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 8.3 核心代码

```javascript
// 第一步：检索
const retrievedDiaries = await retrieveRelevantDiaries(question, 2);

// 第二步：增强（构建带上下文的 Prompt）
const context = retrievedDiaries
  .map((diary, i) => `[日记 ${i + 1}]\n日期: ${diary.date}\n心情: ${diary.mood}\n内容: ${diary.content}`)
  .join('\n\n━━━━━\n\n');

const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题...
请根据以下日记内容回答问题：
${context}
用户问题: ${question}`;

// 第三步：生成
const response = await model.invoke(prompt);
```

### 8.4 RAG 与直接提问的区别

| 对比项 | 直接问 LLM | RAG |
|--------|-----------|-----|
| 数据来源 | 模型训练数据（过时、无私有数据）| 实时检索的最新私有数据 |
| 幻觉风险 | 高（可能编造事实）| 低（基于真实文档回答）|
| 可追溯性 | 无法验证来源 | 可以追溯到具体文档 |
| 时效性 | 受训练截止日期限制 | 实时更新 |

### 运行命令

```bash
node milvus-test/src/rag.mjs
```

---

## 九、最佳实践

### 9.1 索引选择指南

| 数据规模 | 推荐索引 | 原因 |
|----------|---------|------|
| < 1 万 | FLAT | 数据少，暴力搜索也很快 |
| 1 万 ~ 100 万 | IVF_FLAT | 精度和速度的最佳平衡 |
| 100 万 ~ 1000 万 | HNSW | 查询速度极快，内存够就用 |
| > 1000 万 | DiskANN | 内存不够时的选择 |

### 9.2 关键注意事项

1. **Embedding 模型一致性**：写入和查询必须用同一个模型
2. **向量维度一致性**：Collection Schema 的 dim 必须和 Embedding 输出维度完全一致
3. **Load 不能忘**：创建/插入后必须 `loadCollection` 才能查询
4. **更新 = 重新 Embedding + Upsert**：内容变了向量也要变
5. **DashScope 批量限制**：每批最多 10 条 Embedding 输入

### 9.3 生产环境建议

- 添加 `hasCollection` 判断，避免重复建表
- 添加连接关闭（`client.closeConnection()`），规范资源管理
- 使用 `try-catch` 完整捕获错误栈，方便排查
- 考虑 Milvus Cloud（Zilliz Cloud）免运维方案
- RAG 场景中为 top_k 设置合理值（通常 3~5）

---

## 十、运行命令汇总

```bash
# 第 1 步：插入数据（首次必须先执行）
node milvus-test/src/insert.mjs

# 第 2 步：查询数据
node milvus-test/src/query.mjs

# 第 3 步：更新数据
node milvus-test/src/update.mjs

# 第 4 步：删除数据
node milvus-test/src/delete.mjs

# 第 5 步：RAG 问答
node milvus-test/src/rag.mjs
```

---

## 十一、参考资源

- [Milvus 官方文档](https://milvus.io/docs)
- [Milvus Node.js SDK](https://github.com/milvus-io/milvus-sdk-node)
- [IVF_FLAT 索引详解](https://milvus.io/docs/ivf-flat.md)
- [Milvus 相似度度量](https://milvus.io/docs/v2.3.x/metric.md)
- [IVF vs HNSW 索引对比](https://faun.pub/ivf-vs-hnsw-indexing-in-milvus-ba18ad91e8d3)
- [Milvus 2025 Roadmap](https://milvus.io/blog/milvus-2025-roadmap-tell-us-what-you-think.md)
- [Milvus 应用场景](https://milvus.io/use-cases)
