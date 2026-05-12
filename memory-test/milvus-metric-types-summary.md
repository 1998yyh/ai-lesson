# Milvus 常见相似度指标 metric_type 总结

在 Milvus 中创建向量索引或执行向量检索时，经常需要指定 `metric_type`。

例如：

```javascript
await client.createIndex({
  collection_name: COLLECTION_NAME,
  field_name: 'vector',
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
});
```

`metric_type` 的作用是告诉 Milvus：

> 两个向量之间到底怎么算“相似”？

不同的相似度指标适合不同类型的向量和业务场景。选错指标，检索结果可能会非常离谱。

---

## 1. COSINE：余弦相似度

Milvus 写法：

```javascript
metric_type: MetricType.COSINE
```

COSINE 比较的是两个向量的**方向是否接近**。

它不太关心向量长度，更关心向量在高维空间里的夹角。

公式：

```text
cosine(a, b) = (a · b) / (|a| * |b|)
```

其中：

- `a · b`：两个向量的点积
- `|a|`：向量 a 的长度
- `|b|`：向量 b 的长度

如果两个文本语义接近，它们的向量方向通常也会更接近。

例如：

```text
A: 我喜欢看电影
B: 周末我经常去电影院
C: 我是一名软件工程师
```

A 和 B 的语义更接近，所以 A 和 B 的 COSINE 相似度通常更高。

### 适合场景

- 文本语义检索
- RAG 检索增强生成
- 长期记忆检索
- 问答系统
- 语义相似度匹配

### 特点

| 特性 | 说明 |
|---|---|
| 越大越相似 | 是 |
| 是否关注方向 | 非常关注 |
| 是否关注长度 | 不太关注 |
| 文本 Embedding 是否常用 | 非常常用 |

### 简单记忆

```text
COSINE 看方向，最适合文本语义。
```

---

## 2. L2：欧氏距离

Milvus 写法：

```javascript
metric_type: MetricType.L2
```

L2 比较的是两个向量在空间中的**直线距离**。

公式：

```text
L2(a, b) = sqrt((a1 - b1)^2 + (a2 - b2)^2 + ... + (an - bn)^2)
```

可以把它理解成二维平面距离公式的高维版本。

在二维空间里，两点之间距离越近，越相似。

在高维向量空间中也是类似逻辑。

### 适合场景

- 图像向量检索
- 传统机器学习特征
- 空间距离类特征
- 没有做归一化、并且向量长度本身有意义的场景

### 特点

| 特性 | 说明 |
|---|---|
| 越大越相似 | 否，越小越相似 |
| 是否关注方向 | 间接关注 |
| 是否关注长度 | 关注 |
| 文本 Embedding 是否常用 | 不如 COSINE 常用 |

### 注意事项

L2 的结果是距离，不是相似度分数。

所以它的含义是：

```text
距离越小，越相似。
```

这点和 COSINE、IP 不一样，别在排序的时候搞反。

### 简单记忆

```text
L2 看距离，适合空间特征、图像特征、传统特征。
```

---

## 3. IP：Inner Product 内积

Milvus 写法：

```javascript
metric_type: MetricType.IP
```

IP 表示 Inner Product，也就是两个向量的内积 / 点积。

公式：

```text
IP(a, b) = a1*b1 + a2*b2 + ... + an*bn
```

IP 同时会受到向量方向和向量长度的影响。

### 适合场景

- 推荐系统
- 召回排序
- 深度学习模型输出的向量
- 已经做过归一化的文本向量

### 特点

| 特性 | 说明 |
|---|---|
| 越大越相似 | 是 |
| 是否关注方向 | 关注 |
| 是否关注长度 | 关注 |
| 文本 Embedding 是否常用 | 取决于模型输出是否归一化 |

### IP 和 COSINE 的关系

如果向量已经归一化，也就是每个向量长度都等于 1：

```text
|a| = 1
|b| = 1
```

那么 COSINE 公式会变成：

```text
cosine(a, b) = (a · b) / (1 * 1) = a · b
```

也就是说：

```text
归一化后的 COSINE 和 IP 排序通常非常接近。
```

### 简单记忆

```text
IP 看点积，适合推荐系统和归一化向量。
```

---

## 4. JACCARD：集合相似度

Milvus 写法：

```javascript
metric_type: MetricType.JACCARD
```

JACCARD 常用于集合相似度或二值向量场景。

它比较的是两个集合的交集和并集比例。

公式：

```text
J(A, B) = |A ∩ B| / |A ∪ B|
```

例如：

```text
用户 A 喜欢：电影、篮球、机器学习
用户 B 喜欢：电影、篮球、音乐
```

交集是：

```text
电影、篮球
```

并集是：

```text
电影、篮球、机器学习、音乐
```

所以 JACCARD 相似度是：

```text
2 / 4 = 0.5
```

### 适合场景

- 标签集合匹配
- 用户兴趣集合
- 二值特征
- 稀疏集合特征

### 特点

| 特性 | 说明 |
|---|---|
| 越大越相似 | 是 |
| 是否适合普通文本 Embedding | 不适合 |
| 是否适合集合数据 | 适合 |
| 是否适合二值向量 | 适合 |

### 简单记忆

```text
JACCARD 看集合重合度，适合标签和二值集合。
```

---

## 5. HAMMING：汉明距离

Milvus 写法：

```javascript
metric_type: MetricType.HAMMING
```

HAMMING 用来比较两个二进制向量有多少位不同。

例如：

```text
A = 101100
B = 100110
```

逐位比较：

```text
A = 1 0 1 1 0 0
B = 1 0 0 1 1 0
        ^   ^
```

有 2 位不同，所以 HAMMING 距离是 2。

### 适合场景

- 二值向量
- 图像哈希
- 指纹匹配
- 快速粗筛

### 特点

| 特性 | 说明 |
|---|---|
| 越大越相似 | 否，越小越相似 |
| 是否适合普通文本 Embedding | 不适合 |
| 是否适合二值向量 | 适合 |
| 是否适合哈希匹配 | 适合 |

### 简单记忆

```text
HAMMING 看二进制位差异，适合哈希和指纹。
```

---

## 6. 常见指标对比表

| 指标 | Milvus 写法 | 相似性方向 | 核心含义 | 常见用途 |
|---|---|---|---|---|
| COSINE | `MetricType.COSINE` | 越大越相似 | 看向量方向 | 文本语义、RAG、长期记忆 |
| L2 | `MetricType.L2` | 越小越相似 | 看空间距离 | 图像、传统特征、空间特征 |
| IP | `MetricType.IP` | 越大越相似 | 看向量点积 | 推荐系统、归一化向量、召回排序 |
| JACCARD | `MetricType.JACCARD` | 越大越相似 | 看集合重合度 | 标签集合、二值集合 |
| HAMMING | `MetricType.HAMMING` | 越小越相似 | 看二进制位差异 | 哈希、指纹、二值向量 |

---

## 7. 文本 RAG 应该怎么选

当前项目的场景是：

```text
对话文本 -> Embedding -> Milvus -> RAG / Memory 检索
```

这种场景优先推荐：

```javascript
metric_type: MetricType.COSINE
```

原因是文本 Embedding 通常更关注语义方向，而 COSINE 正好适合比较方向相似度。

如果确认模型输出已经做过归一化，也可以考虑：

```javascript
metric_type: MetricType.IP
```

因为归一化后的 IP 和 COSINE 排序结果通常接近。

不建议随便把文本 RAG 改成 L2，除非你明确知道当前 Embedding 模型的输出特性，并且通过实验验证 L2 效果更好。

---

## 8. 如何选择 metric_type

可以按下面的规则快速判断：

```text
如果是文本语义、RAG、长期记忆：优先 COSINE
如果是推荐系统、召回排序、归一化向量：考虑 IP
如果是图像特征、空间距离、传统 ML 特征：考虑 L2
如果是标签集合、兴趣集合、二值集合：考虑 JACCARD
如果是哈希、指纹、二进制向量：考虑 HAMMING
```

---

## 9. 当前项目建议

对于 `memory-test/src/memory/insert-conversations.mjs` 里的对话记忆写入示例：

```javascript
await client.createIndex({
  collection_name: COLLECTION_NAME,
  field_name: 'vector',
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
});
```

建议继续使用 `MetricType.COSINE`。

因为这个示例存储的是自然语言对话内容，后续检索时也是根据用户问题寻找语义接近的历史对话。

这种场景下，COSINE 是最直观、最常见、也最适合初学者理解的选择。

---

## 10. 一句话总结

```text
COSINE：看方向，最适合文本语义。
L2：看距离，适合图像和空间特征。
IP：看点积，适合推荐和归一化向量。
JACCARD：看集合重合度，适合标签和二值集合。
HAMMING：看二进制位差异，适合哈希和指纹。
```

在文本 RAG 和长期记忆系统里，默认优先使用 COSINE；除非有明确实验依据，否则不要手欠乱换。
