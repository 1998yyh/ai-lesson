/**
 * ============================================================
 * Milvus 向量数据库 — 日记数据插入示例
 * ============================================================
 *
 * 【文件概述】
 * 本文件演示了使用 Milvus 向量数据库完成「结构化数据 + 向量」入库的完整流程：
 *   1. 连接本地 Milvus 实例
 *   2. 创建 Collection（类似关系型数据库的"表"）
 *   3. 为向量字段创建索引（加速后续检索）
 *   4. 加载 Collection 到内存
 *   5. 将日记文本通过 Embedding 模型转为向量，连同元数据一起插入
 *
 * 【与 rag-test 模块的关系】
 * rag-test/hello-rag.mjs 使用的是 LangChain 内置的 MemoryVectorStore（内存向量库），
 * 数据随进程退出就丢了。本模块引入 Milvus —— 一个生产级向量数据库，数据持久化存储，
 * 支持亿级向量的高性能检索，适合正式项目使用。
 *
 * 【核心概念解释】
 * - Collection：Milvus 中的数据容器，类似 MySQL 的表。每个 Collection 有固定的 Schema。
 * - Field（字段）：Collection 的列定义，需要指定数据类型（VarChar / FloatVector / Array 等）。
 * - Index（索引）：向量检索的加速结构。IVF_FLAT 是最基础的倒排索引，先聚类再暴力搜索。
 * - Metric（度量）：向量相似度的计算方式。COSINE（余弦相似度）是文本场景最常用的。
 * - Load：Milvus 需要先把 Collection 加载到内存才能查询，这一步不能省。
 *
 * 【实现点评】
 * 优点：
 *   - 流程清晰完整，从建表 → 建索引 → 加载 → 插入，一气呵成，适合学习
 *   - Schema 设计合理，包含主键、向量、文本内容、日期、心情、标签，覆盖了常见的元数据类型
 *   - 使用 Array 类型存储 tags，展示了 Milvus 对复杂类型的支持
 *   - 用 Promise.all 并行生成 5 条 Embedding，效率较高
 *
 * 不足 / 可改进：
 *   - 没有做"Collection 已存在"的判断，重复运行会报错（建议加 hasCollection 检查）
 *   - 没有 search 示例，只有 insert，学习者看完不知道怎么查（配套 search.mjs 会更好）
 *   - 错误处理只打了 message，丢失了 stack trace，排查问题不方便
 *   - VarChar max_length 给了 5000，对于日记内容可能不够（中文一个字 3 bytes UTF-8）
 *   - 缺少连接关闭（client.closeConnection），虽然脚本结束会自动断开，但不够规范
 *
 * 【运行方式】
 *   确保本地 Milvus 已启动（默认端口 19530），然后执行：
 *   node milvus-test/src/insert.mjs
 *
 * 【前置依赖】
 *   - 本地运行的 Milvus 实例（推荐 Docker: milvusdb/milvus）
 *   - .env 中配置 DASHSCOPE_API_KEY、DASHSCOPE_BASE_URL、EMBEDDINGS_MODEL_NAME
 */

import 'dotenv/config';
// Milvus Node.js SDK 的核心导入：
// - MilvusClient: 客户端，负责与 Milvus 服务端通信
// - DataType: 字段数据类型枚举（VarChar、FloatVector、Array 等）
// - MetricType: 向量距离度量方式枚举（COSINE、L2、IP 等）
// - IndexType: 向量索引类型枚举（IVF_FLAT、HNSW、ANNOY 等）
import { MilvusClient, DataType, MetricType, IndexType } from '@zilliz/milvus2-sdk-node';
// LangChain 的 Embedding 模型封装，底层调用通义千问的 text-embedding 接口
// 它的作用是把一段文字转成一个固定维度的浮点数数组（向量），用于相似度计算
import { OpenAIEmbeddings } from '@langchain/openai';

// ============================================================
// 常量定义
// ============================================================

// Collection 名称，相当于数据库里的表名
const COLLECTION_NAME = 'ai_diary';

// 向量维度，必须和 Embedding 模型输出的维度一致
// 通义千问 text-embedding-v3 默认输出 1024 维向量
const VECTOR_DIM = 1024;

// ============================================================
// 初始化 Embedding 模型
// ============================================================
// 这里复用项目统一的通义千问（DashScope）配置
// 通过 OpenAI 兼容接口调用，所以用 OpenAIEmbeddings 类即可
const embeddings = new OpenAIEmbeddings({
  // 注意：项目 .env 中的变量名是 DASHSCOPE_API_KEY，不是 OPENAI_API_KEY
  apiKey: process.env.DASHSCOPE_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    // DashScope 的 OpenAI 兼容端点
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
  // 指定输出向量的维度，需要和 Collection 的 FloatVector dim 保持一致
  dimensions: VECTOR_DIM,
});

// ============================================================
// 初始化 Milvus 客户端
// ============================================================
// 连接本地 Milvus 实例，默认端口 19530
// 如果用 Docker 部署：docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 将一段文本转为向量（Embedding）
 * 这是 RAG 和向量检索的核心操作：把人类能读的文字，变成机器能计算相似度的数字数组
 *
 * @param {string} text - 需要向量化的文本
 * @returns {Promise<number[]>} - 1024 维的浮点数数组
 */
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

/**
 * 主流程：创建 Collection → 建索引 → 加载 → 插入数据
 */
async function main() {
  try {
    // ============================================================
    // 第一步：连接 Milvus
    // ============================================================
    // MilvusClient 构造时不会立即连接，需要 await connectPromise 确保连接建立
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // ============================================================
    // 第二步：创建 Collection（定义 Schema）
    // ============================================================
    // Collection 的 Schema 类似 SQL 建表语句，需要定义每个字段的名称和类型
    // Milvus 要求每个 Collection 必须有且仅有一个主键字段和至少一个向量字段
    console.log('Creating collection...');
    await client.createCollection({
      collection_name: COLLECTION_NAME,
      fields: [
        // 主键字段：每条记录的唯一标识，类似 SQL 的 PRIMARY KEY
        { name: 'id', data_type: DataType.VarChar, max_length: 50, is_primary_key: true },
        // 向量字段：存储文本的 Embedding 向量，dim 必须和模型输出维度一致
        { name: 'vector', data_type: DataType.FloatVector, dim: VECTOR_DIM },
        // 以下是标量字段（元数据），可用于过滤查询
        { name: 'content', data_type: DataType.VarChar, max_length: 5000 },
        { name: 'date', data_type: DataType.VarChar, max_length: 50 },
        { name: 'mood', data_type: DataType.VarChar, max_length: 50 },
        // Array 类型：存储标签列表，max_capacity 是数组最大长度，max_length 是每个元素的最大字符数
        { name: 'tags', data_type: DataType.Array, element_type: DataType.VarChar, max_capacity: 10, max_length: 50 },
      ],
    });
    console.log('✓ Collection created');

    // ============================================================
    // 第三步：创建向量索引
    // ============================================================
    // 向量索引是加速检索的关键，没有索引的话 Milvus 只能暴力扫描全部向量（很慢）
    // IVF_FLAT：倒排文件索引，先用 K-Means 把向量聚成 nlist 个簇，
    //           查询时只搜索最近的几个簇，大幅减少计算量
    // COSINE：余弦相似度，衡量两个向量方向的接近程度（不关心长度），文本场景首选
    console.log('\nCreating index...');
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: 'vector',
      index_type: IndexType.IVF_FLAT,
      metric_type: MetricType.COSINE,
      // nlist: 聚类中心数量，越大索引越精确但构建越慢
      // 经验值：数据量 < 100w 时设 1024 就够了
      params: { nlist: 1024 },
    });
    console.log('✓ Index created');

    // ============================================================
    // 第四步：加载 Collection 到内存
    // ============================================================
    // Milvus 的设计是"存算分离"——数据存在磁盘，查询在内存
    // 必须先 loadCollection 把数据加载到内存，之后才能执行 search 和 query
    console.log('\nLoading collection...');
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log('✓ Collection loaded');

    // ============================================================
    // 第五步：准备日记数据 & 生成 Embedding & 插入
    // ============================================================
    console.log('\nInserting diary entries...');

    // 模拟 5 篇日记数据，每篇包含内容、日期、心情标签、分类标签
    const diaryEntries = [
      {
        id: 'diary_001',
        content: '今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。',
        date: '2026-01-10',
        mood: 'happy',
        tags: ['生活', '散步'],
      },
      {
        id: 'diary_002',
        content: '今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。',
        date: '2026-01-11',
        mood: 'excited',
        tags: ['工作', '成就'],
      },
      {
        id: 'diary_003',
        content: '周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。',
        date: '2026-01-12',
        mood: 'relaxed',
        tags: ['户外', '朋友'],
      },
      {
        id: 'diary_004',
        content: '今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。',
        date: '2026-01-12',
        mood: 'curious',
        tags: ['学习', '技术'],
      },
      {
        id: 'diary_005',
        content: '晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。',
        date: '2026-01-13',
        mood: 'proud',
        tags: ['美食', '家庭'],
      },
    ];

    // 为每篇日记的内容生成 Embedding 向量
    // Promise.all 并行调用，5 篇日记同时请求 Embedding 接口，省时间
    console.log('Generating embeddings...');
    const diaryData = await Promise.all(
      diaryEntries.map(async (diary) => ({
        ...diary,
        // 把 content 文本转为 1024 维向量，存入 vector 字段
        vector: await getEmbedding(diary.content),
      }))
    );

    // 批量插入到 Milvus Collection
    // insert 返回的 insert_cnt 表示成功插入的记录数
    const insertResult = await client.insert({
      collection_name: COLLECTION_NAME,
      data: diaryData,
    });
    console.log(`✓ Inserted ${insertResult.insert_cnt} records\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

// 启动主流程
main();
