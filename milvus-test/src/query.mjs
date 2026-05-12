/**
 * Milvus 向量检索示例 — 查询篇
 *
 * 这个文件演示怎么从 Milvus 向量数据库里检索相似内容：
 *   1. 把用户的查询文本通过 Embedding 模型转成向量
 *   2. 拿这个向量去 Milvus 里做相似度搜索（余弦相似度）
 *   3. 返回最相关的几条记录
 *
 * 前置条件：
 *   - Milvus 服务已启动（默认 localhost:19530）
 *   - 已通过 insert.mjs 插入过数据
 *   - .env 中配置了 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL
 */

import 'dotenv/config';
// OpenAIEmbeddings: 文本向量化模型，把查询文本转成向量用于检索
import { OpenAIEmbeddings } from '@langchain/openai';
// MilvusClient: Milvus 向量数据库的 Node.js 客户端
// MetricType: 相似度度量类型（余弦相似度、欧氏距离等）
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';

// ============================================================
// 配置常量
// COLLECTION_NAME: Milvus 中的集合名（类比关系数据库的"表"）
// VECTOR_DIM: 向量维度，必须和插入时用的 Embedding 模型输出维度一致
// ============================================================
const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

// ============================================================
// 初始化 Embedding 模型
// 查询时也需要 Embedding 模型，因为要把查询文本转成向量
// 这个模型必须和插入数据时用的是同一个，否则维度和语义空间对不上
// ============================================================
const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.DASHSCOPE_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
  dimensions: VECTOR_DIM,
});

// ============================================================
// 初始化 Milvus 客户端
// 连接本地运行的 Milvus 服务（默认端口 19530）
// ============================================================
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 把文本转成向量
 * embedQuery 是 LangChain 提供的方法，专门用于把单条查询文本转成向量
 * （和 embedDocuments 的区别：embedQuery 处理单条，embedDocuments 处理批量）
 */
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

async function main() {
  try {
    // 第一步：连接 Milvus
    console.log('正在连接 Milvus...');
    await client.connectPromise;
    console.log('✓ 连接成功\n');

    // 第二步：向量相似度搜索
    // 核心原理：把查询文本转成向量，然后在 Milvus 里找最"近"的几条记录
    // "近" 是通过余弦相似度（COSINE）来衡量的，值越接近 1 越相似
    const query = '我想看看关于户外活动的日记';
    console.log('正在搜索相似日记...');
    console.log(`查询内容: "${query}"\n`);

    // 先把查询文本转成向量
    const queryVector = await getEmbedding(query);

    // 在 Milvus 中执行向量搜索
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME, // 要搜索的集合
      vector: queryVector,              // 查询向量
      limit: 2,                         // 返回最相似的 2 条结果
      metric_type: MetricType.COSINE,   // 相似度计算方式：余弦相似度
      output_fields: ['id', 'content', 'date', 'mood', 'tags'], // 需要返回的字段
    });

    // 第三步：展示搜索结果
    console.log(`找到 ${searchResult.results.length} 条结果:\n`);
    searchResult.results.forEach((item, index) => {
      console.log(`${index + 1}. [相似度: ${item.score.toFixed(4)}]`);
      console.log(`   ID: ${item.id}`);
      console.log(`   日期: ${item.date}`);
      console.log(`   心情: ${item.mood}`);
      console.log(`   标签: ${item.tags?.join(', ')}`);
      console.log(`   内容: ${item.content}\n`);
    });
  } catch (error) {
    console.error('出错了:', error.message);
  }
}

main();
