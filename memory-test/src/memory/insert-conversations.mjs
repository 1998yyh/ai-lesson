/**
 * Milvus 对话记忆写入示例
 *
 * 这个文件演示“长期记忆 / 向量记忆”的写入阶段：
 *   1. 准备几段模拟的用户对话文本
 *   2. 使用 Embedding 模型把文本转成向量
 *   3. 在 Milvus 中创建集合、索引并加载集合
 *   4. 把“原文 + 向量 + 元数据”插入向量数据库
 *
 * 后续检索阶段就可以把用户问题也转成向量，然后在 Milvus 里找语义最接近的历史对话。
 * 这就是 RAG / Memory 系统里最核心的一步：先把知识变成可检索的向量。
 */

import 'dotenv/config';

// OpenAIEmbeddings 只是 LangChain 的 OpenAI 兼容封装；这里实际可以接通义千问等兼容接口。
import { OpenAIEmbeddings } from '@langchain/openai';
// MilvusClient 用来连接 Milvus；DataType、MetricType、IndexType 用来声明集合字段和向量索引策略。
import { DataType, IndexType, MetricType, MilvusClient } from '@zilliz/milvus2-sdk-node';

// --- Milvus 集合与向量维度配置 ---

// 集合可以理解为关系型数据库里的“表”，这里专门存对话记忆。
const COLLECTION_NAME = 'conversations';
// 向量维度必须和 Embedding 模型输出维度一致；维度不匹配时，插入 Milvus 会直接报错。
const VECTOR_DIM = 1024;

// --- Embedding 模型初始化 ---

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: 'text-embedding-v3',
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
  dimensions: VECTOR_DIM,
});

// --- Milvus 客户端初始化 ---

// localhost:19530 是 Milvus 默认的 gRPC 地址；本示例假设你已经在本机启动了 Milvus 服务。
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 获取单段文本的向量表示。
 *
 * Embedding 的作用不是“理解并回答”，而是把文本压缩成一组浮点数。
 * 语义相近的文本，向量距离通常也更近，所以后续才能做相似度检索。
 */
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

async function main() {
  try {
    console.log('连接到 Milvus...');
    await client.connectPromise;
    console.log('✓ 已连接\n');

    // --- 创建集合：定义 Milvus 中每条对话记录长什么样 ---

    console.log('创建集合...');
    await client.createCollection({
      collection_name: COLLECTION_NAME,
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
          dim: VECTOR_DIM,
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
    console.log('✓ 集合已创建');

    // --- 创建索引：让向量检索从“全表硬扫”变成更高效的近似搜索 ---

    console.log('\n创建索引...');
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: 'vector',
      index_type: IndexType.IVF_FLAT,
      metric_type: MetricType.COSINE,
    });
    console.log('✓ 索引已创建');

    // --- 加载集合：Milvus 需要把集合加载到内存后才能执行向量搜索 ---

    console.log('\n加载集合...');
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log('✓ 集合已加载');

    // --- 准备模拟对话数据：这些内容将作为“历史记忆”被向量化保存 ---

    console.log('\n插入对话数据...');
    const conversations = [
      {
        id: 'conv_001',
        content: '用户: 我叫赵六，是一名数据科学家\n助手: 很高兴认识你，赵六！数据科学是一个很有趣的领域。',
        round: 1,
        timestamp: new Date().toISOString(),
      },
      {
        id: 'conv_002',
        content: '用户: 我最近在研究机器学习算法\n助手: 机器学习确实很有意思，你在研究哪些算法呢？',
        round: 2,
        timestamp: new Date().toISOString(),
      },
      {
        id: 'conv_003',
        content: '用户: 我喜欢打篮球和看电影\n助手: 运动和文化娱乐都是很好的爱好！',
        round: 3,
        timestamp: new Date().toISOString(),
      },
      {
        id: 'conv_004',
        content: '用户: 我周末经常去电影院\n助手: 看电影是很好的放松方式。',
        round: 4,
        timestamp: new Date().toISOString(),
      },
      {
        id: 'conv_005',
        content: '用户: 我的职业是软件工程师\n助手: 软件工程师是个很有前景的职业！',
        round: 5,
        timestamp: new Date().toISOString(),
      },
    ];

    /**
     * Promise.all 会并发生成多条文本的向量。
     *
     * 这里数据量很小，并发可以让示例更直观；真实生产环境要注意 Embedding 接口限流，
     * 通常需要按 batch 分批处理，别一股脑全怼上去，接口会骂你比老王还难听。
     */
    console.log('生成向量嵌入...');
    const conversationData = await Promise.all(
      conversations.map(async (conv) => ({
        ...conv,
        vector: await getEmbedding(conv.content),
      })),
    );

    // 插入时同时保存原文和向量：原文用于最终展示，向量用于相似度检索。
    const insertResult = await client.insert({
      collection_name: COLLECTION_NAME,
      data: conversationData,
    });
    console.log(`✓ 已插入 ${insertResult.insert_cnt} 条记录\n`);

    console.log('='.repeat(60));
    console.log('说明：已成功将对话数据插入到 Milvus 向量数据库');
    console.log('这些对话数据将用于后续的 RAG 检索');
    console.log('='.repeat(60) + '\n');
  } catch (error) {
    // Milvus 未启动、集合已存在、Embedding 接口鉴权失败，都可能走到这里。
    // 教学示例里直接打印错误信息，方便学习者先定位是哪一环挂了。
    console.error('错误:', error.message);
  }
}

main();
