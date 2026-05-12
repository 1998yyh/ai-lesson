/**
 * ============================================================
 * Milvus 向量数据库 — 数据删除示例
 * ============================================================
 *
 * 【文件概述】
 * 本文件演示 Milvus 中三种常见的删除操作：
 *   1. 按主键 ID 删除单条记录
 *   2. 按主键 ID 列表批量删除多条记录
 *   3. 按条件表达式删除（类似 SQL 的 WHERE 子句）
 *
 * 【Milvus 删除机制】
 * Milvus 的删除不是立即物理删除，而是"标记删除"（逻辑删除）：
 *   - 被删除的数据会被标记为 deleted，查询时自动过滤掉
 *   - 物理删除发生在后台的 compaction（压缩）过程中
 *   - 这种设计是为了保证高并发下的性能和一致性
 *
 * 【filter 表达式语法】
 * Milvus 使用类似 SQL 的布尔表达式来筛选数据：
 *   - 等值匹配: `id == "diary_001"`
 *   - IN 查询:   `id in ["diary_001", "diary_002"]`
 *   - 条件匹配: `mood == "sad"`
 *   - 更多语法见官方文档的 Boolean Expression 章节
 *
 * 【学习路径】
 * 建议按以下顺序学习 milvus-test 模块：
 *   insert.mjs → query.mjs → update.mjs → delete.mjs（本文件）→ rag.mjs
 *
 * 【前置条件】
 *   - 本地运行 Milvus 实例（默认 localhost:19530）
 *   - 已通过 insert.mjs 插入过数据（否则删除操作不会报错，但 delete_cnt 为 0）
 *
 * 【运行方式】
 *   node milvus-test/src/delete.mjs
 *
 * 【注意事项】
 *   本文件不需要 Embedding 模型——删除操作只需要知道"删谁"，不需要生成向量。
 *   因此也不需要 DASHSCOPE_API_KEY 等环境变量（只需要 Milvus 连接地址）。
 */

import 'dotenv/config';

// MilvusClient: Milvus 向量数据库的 Node.js 客户端
import { MilvusClient } from '@zilliz/milvus2-sdk-node';

// ============================================================
// 常量配置
// COLLECTION_NAME: 要操作的集合名，和 insert.mjs 中创建的集合保持一致
// ============================================================
const COLLECTION_NAME = 'ai_diary';

// ============================================================
// 初始化 Milvus 客户端
// ============================================================
const client = new MilvusClient({
  address: 'localhost:19530',
});

// ============================================================
// 主函数：演示三种删除方式
// ============================================================
async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // --- 方式一：按主键删除单条记录 ---
    // 最常见的场景：用户删除某一篇日记
    // filter 使用 == 精确匹配主键字段
    console.log('Deleting diary entry...');
    const deleteId = 'diary_005';

    const result = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `id == "${deleteId}"`,
    });

    console.log(`✓ Deleted ${result.delete_cnt} record(s)`);
    console.log(`  ID: ${deleteId}\n`);

    // --- 方式二：按主键列表批量删除 ---
    // 场景：用户勾选多条日记，点击"批量删除"
    // filter 使用 in 语法，类似 SQL 的 WHERE id IN (...)
    console.log('Batch deleting diary entries...');
    const deleteIds = ['diary_002', 'diary_003'];
    const idsStr = deleteIds.map(id => `"${id}"`).join(', ');

    const batchResult = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `id in [${idsStr}]`,
    });

    console.log(`✓ Batch deleted ${batchResult.delete_cnt} record(s)`);
    console.log(`  IDs: ${deleteIds.join(', ')}\n`);

    // --- 方式三：按条件表达式删除 ---
    // 场景：删除所有心情为"sad"的日记（按元数据字段筛选）
    // 这种方式不需要知道具体 ID，根据字段条件批量清理
    // ⚠️ 注意：条件删除影响范围大，生产环境务必谨慎使用
    console.log('Deleting by condition...');
    const conditionResult = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `mood == "sad"`,
    });

    console.log(`✓ Deleted ${conditionResult.delete_cnt} record(s) with mood="sad"\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
