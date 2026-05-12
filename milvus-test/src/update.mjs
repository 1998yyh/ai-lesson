/**
 * ============================================================
 * Milvus 向量数据库 — 数据更新（Upsert）示例
 * ============================================================
 *
 * 【文件概述】
 * 本文件演示如何在 Milvus 中更新已有的向量数据。
 * Milvus 不支持传统数据库的 UPDATE 语句，而是通过 upsert（insert or update）实现：
 *   - 如果主键已存在 → 覆盖旧数据（相当于更新）
 *   - 如果主键不存在 → 插入新数据
 *
 * 【为什么需要 upsert？】
 * 场景举例：用户修改了一篇日记的内容，此时不仅要更新文本字段，
 * 还要重新生成 Embedding 向量（因为内容变了，向量也要跟着变），
 * 然后用 upsert 把新数据写回 Milvus，覆盖同 ID 的旧记录。
 *
 * 【学习路径】
 * 建议按以下顺序学习 milvus-test 模块：
 *   insert.mjs → query.mjs → update.mjs（本文件）→ rag.mjs
 *
 * 【前置条件】
 *   - 本地运行 Milvus 实例（默认 localhost:19530）
 *   - 已通过 insert.mjs 插入过数据（否则 upsert 等同于 insert）
 *   - .env 中配置好 DASHSCOPE_API_KEY、DASHSCOPE_BASE_URL、EMBEDDINGS_MODEL_NAME
 *
 * 【运行方式】
 *   node milvus-test/src/update.mjs
 */

import 'dotenv/config';

// MilvusClient: Milvus 向量数据库的 Node.js 客户端
import { MilvusClient } from '@zilliz/milvus2-sdk-node';
// OpenAIEmbeddings: 文本向量化模型，把文字转成数字向量
// 这里虽然叫 "OpenAI"，但通过配置 baseURL 指向通义千问的 DashScope 兼容接口
import { OpenAIEmbeddings } from '@langchain/openai';

// ============================================================
// 常量配置
// COLLECTION_NAME: Milvus 中的集合名（类比关系数据库的"表"）
// VECTOR_DIM: 向量维度，必须和 insert.mjs 中创建 Collection 时定义的一致
//   - text-embedding-v3 模型支持自定义维度，这里用 1024 维
// ============================================================
const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

// ============================================================
// 初始化 Embedding 模型（文本向量化模型）
// 更新数据时需要重新生成向量：内容变了 → 向量也要重算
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
// address: Milvus 服务地址，本地开发默认 localhost:19530
// ============================================================
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 将文本转为向量
 * 更新操作的核心：内容变了，向量必须重新计算
 * 否则检索时会用旧向量匹配，导致搜索结果不准确
 */
async function getEmbedding(text) {
  return await embeddings.embedQuery(text);
}

// ============================================================
// 主函数：演示 upsert 更新流程
// ============================================================
async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // --- Upsert 更新数据 ---
    // 通过相同的主键 ID 实现"更新"效果
    // Milvus 会自动判断：ID 存在则覆盖，不存在则新增
    console.log('Updating diary entry...');
    const updateId = 'diary_001';
    const updatedContent = {
      id: updateId,
      content: '今天下了一整天的雨，心情很糟糕。工作上遇到了很多困难，感觉压力很大。一个人在家，感觉特别孤独。',
      date: '2026-01-10',
      mood: 'sad',
      tags: ['生活', '散步', '朋友'],
    };

    // 重新生成 Embedding 向量（内容变了，向量也要跟着变）
    console.log('Generating new embedding...');
    const vector = await getEmbedding(updatedContent.content);
    const updateData = { ...updatedContent, vector };

    // upsert: 如果 diary_001 已存在则覆盖，不存在则插入
    const result = await client.upsert({
      collection_name: COLLECTION_NAME,
      data: [updateData],
    });

    console.log(`✓ Updated diary entry: ${updateId}`);
    console.log(`  New content: ${updatedContent.content}`);
    console.log(`  New mood: ${updatedContent.mood}`);
    console.log(`  New tags: ${updatedContent.tags.join(', ')}\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
