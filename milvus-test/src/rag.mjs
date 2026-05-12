/**
 * RAG + Milvus 向量数据库 实战示例
 *
 * 本文件演示如何将 Milvus（企业级向量数据库）集成到 RAG 流程中：
 *   1. 连接本地 Milvus 实例
 *   2. 将用户问题通过 Embedding 模型转为向量
 *   3. 在 Milvus 中进行向量相似度搜索，找出最相关的日记条目
 *   4. 把检索到的日记作为上下文，送给 LLM 生成温暖贴心的回答
 *
 * 与 rag-test/hello-rag.mjs 的区别：
 *   - hello-rag 使用内存向量库（MemoryVectorStore），数据重启即丢失
 *   - 本文件使用 Milvus，数据持久化存储，支持海量数据和高并发查询
 *   - Milvus 适合生产环境，支持分布式部署、索引优化、混合搜索等高级特性
 *
 * 前置条件：
 *   - 本地运行 Milvus 实例（默认 localhost:19530）
 *   - 已通过 ingest.mjs 或其他方式将日记数据写入 Milvus 的 ai_diary 集合
 *   - .env 中配置好 DASHSCOPE_API_KEY 等环境变量
 */

import 'dotenv/config';
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';

// ============================================================
// 常量配置
// COLLECTION_NAME: Milvus 中的集合名（类似关系数据库的"表"）
// VECTOR_DIM: 向量维度，必须和 Embedding 模型输出维度一致
//   - text-embedding-v3 模型支持自定义维度，这里用 1024 维
//   - 维度越高精度越好，但存储和计算成本也越高
// ============================================================
const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

// ============================================================
// 初始化 LLM（大语言模型）
// 负责最终根据检索到的日记上下文，生成自然语言回答
// temperature: 0.7 让回答更有创意和温度感，适合情感类对话
// ============================================================
const model = new ChatOpenAI({
  temperature: 0.7,
  model: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 初始化 Embedding 模型（文本向量化模型）
// 用于把用户的问题转成向量，然后去 Milvus 里做相似度匹配
// dimensions: 指定输出维度为 1024，需要和 Milvus 集合中存储的向量维度一致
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
// 连接本地 Milvus 实例，默认端口 19530
// 如果 Milvus 部署在远程服务器，修改 address 即可
// ============================================================
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 获取文本的向量嵌入（Embedding）
 *
 * 把一段文字转成一组浮点数（向量），用于后续的相似度计算
 * 原理：语义相近的文本，转出来的向量在高维空间中距离更近
 *
 * @param {string} text - 需要向量化的文本
 * @returns {Promise<number[]>} - 1024 维的浮点数数组
 */
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

/**
 * 从 Milvus 中检索与问题最相关的日记条目
 *
 * 工作流程：
 *   1. 把问题文本转成向量
 *   2. 用这个向量去 Milvus 做 Cosine 相似度搜索
 *   3. 返回相似度最高的 k 条日记
 *
 * MetricType.COSINE（余弦相似度）：
 *   - 值域 [0, 1]，1 表示完全相同，0 表示完全无关
 *   - 相比欧氏距离，余弦相似度更关注方向而非绝对大小
 *   - 适合文本语义相似度计算
 *
 * @param {string} question - 用户提出的问题
 * @param {number} k - 返回最相似的 k 条结果（默认 2）
 * @returns {Promise<Array>} - 检索到的日记条目数组
 */
async function retrieveRelevantDiaries(question, k = 2) {
  try {
    // 第一步：将问题文本转为向量
    const queryVector = await getEmbedding(question);

    // 第二步：在 Milvus 中执行向量相似度搜索
    // output_fields: 指定要返回的字段（除了向量本身，还想拿到哪些业务字段）
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryVector,
      limit: k,
      metric_type: MetricType.COSINE,
      output_fields: ['id', 'content', 'date', 'mood', 'tags'],
    });

    return searchResult.results;
  } catch (error) {
    console.error('检索日记时出错:', error.message);
    return [];
  }
}

/**
 * RAG 主流程：检索 + 生成
 *
 * 完整的 RAG 流程：
 *   1. Retrieve（检索）：从 Milvus 中找到与问题相关的日记
 *   2. Augment（增强）：把检索到的日记拼接成上下文，塞进 Prompt
 *   3. Generate（生成）：LLM 基于上下文生成最终回答
 *
 * @param {string} question - 用户的问题
 * @param {number} k - 检索的日记数量
 * @returns {Promise<string>} - AI 生成的回答
 */
async function answerDiaryQuestion(question, k = 2) {
  try {
    console.log('='.repeat(80));
    console.log(`问题: ${question}`);
    console.log('='.repeat(80));

    // ──────────────────────────────────────────────────────────
    // 第一步：Retrieve（检索）
    // 从 Milvus 向量数据库中找出语义最相关的 k 篇日记
    // ──────────────────────────────────────────────────────────
    console.log('\n【第一步：检索相关日记】');
    const retrievedDiaries = await retrieveRelevantDiaries(question, k);

    if (retrievedDiaries.length === 0) {
      console.log('未找到相关日记');
      return '抱歉，我没有找到相关的日记内容。';
    }

    // 打印检索结果，方便调试和理解检索质量
    retrievedDiaries.forEach((diary, i) => {
      console.log(`\n  [日记 ${i + 1}] 相似度: ${diary.score.toFixed(4)}`);
      console.log(`  日期: ${diary.date}`);
      console.log(`  心情: ${diary.mood}`);
      console.log(`  标签: ${diary.tags?.join(', ')}`);
      console.log(`  内容: ${diary.content}`);
    });

    // ──────────────────────────────────────────────────────────
    // 第二步：Augment（增强）
    // 把检索到的日记格式化成上下文文本，作为 Prompt 的一部分
    // 这一步是 RAG 的精髓——让 LLM "看到" 它原本不知道的私有数据
    // ──────────────────────────────────────────────────────────
    console.log('\n【第二步：构建上下文 Prompt】');
    const context = retrievedDiaries
      .map((diary, i) => {
        return `[日记 ${i + 1}]
                日期: ${diary.date}
                心情: ${diary.mood}
                标签: ${diary.tags?.join(', ')}
                内容: ${diary.content}`;
      })
      .join('\n\n━━━━━\n\n');

    // 构建完整的 Prompt（系统指令 + 上下文 + 用户问题）
    const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题，用亲切自然的语言。

请根据以下日记内容回答问题：
${context}

用户问题: ${question}

回答要求：
1. 如果日记中有相关信息，请结合日记内容给出详细、温暖的回答
2. 可以总结多篇日记的内容，找出共同点或趋势
3. 如果日记中没有相关信息，请温和地告知用户
4. 用第一人称"你"来称呼日记的作者
5. 回答要有同理心，让用户感到被理解和关心

AI 助手的回答:`;

    // ──────────────────────────────────────────────────────────
    // 第三步：Generate（生成）
    // 把带有上下文的 Prompt 发给 LLM，让它生成最终回答
    // ──────────────────────────────────────────────────────────
    console.log('\n【第三步：AI 生成回答】');
    const response = await model.invoke(prompt);
    console.log(response.content);
    console.log('\n');

    return response.content;
  } catch (error) {
    console.error('回答问题时出错:', error.message);
    return '抱歉，处理您的问题时出现了错误。';
  }
}

// ============================================================
// 主函数：连接 Milvus 并执行 RAG 问答
// ============================================================
async function main() {
  try {
    console.log('正在连接 Milvus 向量数据库...');
    await client.connectPromise;
    console.log('✓ Milvus 连接成功\n');

    // 示例问题：基于 Milvus 中存储的日记数据进行问答
    await answerDiaryQuestion('我最近做了什么让我感到快乐的事情？', 2);
  } catch (error) {
    console.error('错误:', error.message);
  }
}

main();
