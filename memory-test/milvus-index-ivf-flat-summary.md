# Milvus 向量索引 createIndex 底层原理总结

本文总结 `memory-test/src/memory/insert-conversations.mjs` 中这段 Milvus 索引创建代码的作用和底层原理：

```javascript
await client.createIndex({
  collection_name: COLLECTION_NAME,
  field_name: "vector",
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
});
```

这段代码的核心作用是：**给 Milvus 集合中的 `vector` 向量字段创建一个 IVF_FLAT 向量索引，并使用 COSINE 余弦相似度作为检索距离指标。**

---

## 1. 这段代码在做什么

在 RAG 或长期记忆系统中，文本不会直接拿来做语义检索，而是会先通过 Embedding 模型转换成向量。

比如一段对话文本：

```text
用户: 我喜欢看电影
助手: 看电影是很好的放松方式。
```

会被 Embedding 模型转换成类似下面这样的高维数组：

```javascript
[0.012, -0.083, 0.441, ...]
```

在当前示例里，向量字段叫 `vector`，维度是 `1024`。

`createIndex` 的作用就是告诉 Milvus：

> 请你在 `conversations` 集合的 `vector` 字段上创建索引，后面搜索相似向量时不要傻乎乎全表扫描。

---

## 2. `field_name: 'vector'` 表示给哪个字段建索引

集合中通常会有多个字段，例如：

```javascript
{
  name: 'id',
  data_type: DataType.VarChar,
  is_primary_key: true,
}

{
  name: 'vector',
  data_type: DataType.FloatVector,
  dim: 1024,
}

{
  name: 'content',
  data_type: DataType.VarChar,
}
```

其中：

- `id`：记录唯一标识
- `content`：原始文本内容
- `vector`：文本对应的语义向量

Milvus 的向量检索主要发生在 `vector` 字段上，所以 `field_name: 'vector'` 表示：

> 只给 `vector` 这个向量字段建索引。

---

## 3. `metric_type: MetricType.COSINE` 是什么

`COSINE` 表示使用 **余弦相似度** 来衡量两个向量是否相似。

它关心的是两个向量的“方向”是否接近，而不是向量本身的长度。

公式可以简化理解为：

```text
cosine(a, b) = (a · b) / (|a| * |b|)
```

其中：

- `a · b`：两个向量的点积
- `|a|`：向量 a 的长度
- `|b|`：向量 b 的长度

如果两个文本语义相近，它们的向量方向通常也更接近。

例如：

```text
A: 我喜欢看电影
B: 周末我经常去电影院
C: 我是一名软件工程师
```

A 和 B 的语义更接近，所以它们的向量余弦相似度通常会比 A 和 C 更高。

在 RAG、语义搜索、长期记忆检索中，`COSINE` 是非常常见的相似度指标。

---

## 4. 如果没有索引会发生什么

假设 Milvus 里有 100 万条向量。

用户提出一个问题后，系统会先把问题转换成 query vector，然后需要找到最相似的历史向量。

如果没有索引，Milvus 只能这样做：

```text
1. 拿 query vector
2. 逐条和 100 万个 vector 计算 COSINE 相似度
3. 排序
4. 返回最相似的前 k 条
```

这种方式叫 **FLAT 暴力搜索**。

优点是准确，因为每一条都算了。

缺点也很明显：数据量大时会很慢。

所以需要索引来加速检索。

---

## 5. `IndexType.IVF_FLAT` 是什么

`IVF_FLAT` 可以拆成两部分理解：

```text
IVF  = Inverted File，倒排文件索引
FLAT = 在候选分组内部使用原始向量进行精确计算
```

它的核心思想是：

> 不要每次都扫描全部向量，先把向量按相似性分成很多桶，查询时只进入最可能相关的几个桶里搜索。

---

## 6. IVF_FLAT 的底层流程

### 6.1 建索引阶段

Milvus 会对已有向量做聚类，常见思路类似 k-means。

大致流程是：

```text
1. 读取向量数据
2. 根据向量分布训练出多个聚类中心
3. 把每条向量分配到最近的聚类中心
4. 建立 “聚类中心 -> 向量列表” 的倒排结构
```

可以粗略理解成：

```text
cluster_001 -> [vector_1, vector_9, vector_88, ...]
cluster_002 -> [vector_2, vector_5, vector_31, ...]
cluster_003 -> [vector_3, vector_7, vector_42, ...]
```

这些 cluster 就像一个个语义桶。

Milvus 并不是真的知道某个桶叫“电影”、某个桶叫“职业”，它只是根据高维向量的数学距离把相似向量放得更近。

### 6.2 查询阶段

当用户发起查询时：

```text
1. 用户问题先转换成 query vector
2. Milvus 计算 query vector 离哪些聚类中心最近
3. 只进入最相关的几个桶
4. 在桶内逐个计算 COSINE 相似度
5. 排序后返回 topK 结果
```

所以 IVF_FLAT 的本质是：

```text
先粗筛桶，再精扫桶内向量。
```

---

## 7. IVF_FLAT 中的 FLAT 表示什么

`FLAT` 表示进入候选桶之后，Milvus 会使用原始向量做精确距离计算。

也就是说：

- IVF 负责减少搜索范围
- FLAT 负责在候选范围内精确计算

所以 IVF_FLAT 可以理解为：

```text
聚类粗筛 + 桶内原始向量精确扫描
```

它的特点是：

| 特性     | 说明                                                  |
| -------- | ----------------------------------------------------- |
| 查询速度 | 比全量 FLAT 搜索快                                    |
| 准确率   | 通常比较稳定，因为桶内使用原始向量计算                |
| 内存占用 | 比压缩类索引更高                                      |
| 适合场景 | 学习示例、RAG、小中型向量库、对结果稳定性有要求的场景 |

---

## 8. `nlist`：建索引时分多少个桶

IVF_FLAT 通常会配置一个重要参数：`nlist`。

示例：

```javascript
await client.createIndex({
  collection_name: COLLECTION_NAME,
  field_name: "vector",
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
  params: {
    nlist: 128,
  },
});
```

`nlist` 表示聚类桶的数量。

可以粗略理解为：

```text
nlist 越大：桶越多，每个桶越小，查询可能更快，但建索引更慢，也可能漏召回
nlist 越小：桶越少，每个桶越大，查询更慢，但召回通常更稳
```

当前示例中只有 5 条对话数据，所以 `nlist` 的实际意义不大。

但是在真实项目中，如果数据量达到几万、几十万、几百万条，建议显式配置 `nlist`，否则索引效果和行为可能依赖 Milvus 默认值。

---

## 9. `nprobe`：查询时搜索多少个桶

和 `nlist` 对应，查询时通常还会有一个参数叫 `nprobe`。

它表示查询时要探测多少个聚类桶。

例如：

```text
nlist = 128
nprobe = 8
```

意思是：

> 建索引时总共分了 128 个桶，查询时只搜索最相关的 8 个桶。

`nprobe` 的影响：

```text
nprobe 越大：搜索范围越大，召回率越高，但查询更慢
nprobe 越小：搜索范围越小，查询更快，但可能漏掉真正相似的结果
```

所以 IVF_FLAT 的核心调参就是：

```text
nlist 控制建索引时分多少桶
nprobe 控制查询时搜多少桶
```

---

## 10. 在当前文件中的位置

当前文件的整体流程是：

```text
1. 连接 Milvus
2. 创建 collection
3. 创建 vector 索引
4. 加载 collection
5. 准备对话文本
6. 生成 Embedding 向量
7. 插入 “文本 + 向量 + 元数据”
```

被总结的代码位于第 3 步。

它是为后续相似度检索做准备。

需要注意的是，在一些生产流程中，更常见的顺序是：

```text
1. 创建 collection
2. 插入数据
3. flush 数据
4. 创建 index
5. load collection
6. search 查询
```

当前示例是教学代码，主要目的是让学习者先理解：**向量字段需要索引，索引用来加速后续搜索。**

---

## 11. 一句话总结

这段代码底层做的是：

```text
Milvus 给 conversations 集合中的 vector 字段创建 IVF_FLAT 向量索引，
使用 COSINE 余弦相似度衡量语义相似性。
查询时先根据聚类中心找到最可能相关的桶，
再在桶内使用原始向量精确计算相似度，
最后返回最接近的向量记录。
```

更短一点说：

```text
不是查文本，是查向量；
不是全库硬扫，是先分桶再扫描；
不是关键词匹配，是语义相似度匹配。
```
