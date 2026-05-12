/**
 * Retrieval Memory（检索式记忆）示例
 *
 * 这个文件演示一种比普通聊天历史更“聪明”的记忆方式：
 *   1. 每轮对话结束后，把“用户问题 + AI 回答”转成向量，存进 Milvus 向量数据库
 *   2. 下一轮用户提问时，先把问题也转成向量
 *   3. 再去 Milvus 里找语义最相近的历史对话，把它们作为上下文交给大模型
 *
 * 这就是 RAG 思路在“长期记忆”场景里的用法：不是把所有历史都塞进 Prompt，
 * 而是只检索最相关的几段。这样既省 Token，又能避免无关历史干扰模型。
 */

import 'dotenv/config';

// InMemoryChatMessageHistory: LangChain 的内存聊天历史，适合演示短期会话记忆。
import { InMemoryChatMessageHistory } from '@langchain/core/chat_history';
// HumanMessage / SystemMessage: LangChain 的消息对象，用来明确区分用户输入和系统指令。
import { HumanMessage, SystemMessage } from '@langchain/core/messages';
// ChatOpenAI: OpenAI 兼容聊天模型；OpenAIEmbeddings: OpenAI 兼容文本向量模型。
// 本项目实际连接的是 DashScope 的 OpenAI 兼容接口，不是 OpenAI 官方接口。
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
// MilvusClient: Milvus 向量数据库客户端；MetricType: 指定向量相似度计算方式。
import { MetricType, MilvusClient } from '@zilliz/milvus2-sdk-node';

const COLLECTION_NAME = 'conversations';
const VECTOR_DIM = 1024;

// ============================================================
// 第一步：初始化聊天模型
// 聊天模型负责根据“当前问题 + 检索出来的相关历史”生成最终回答。
// ============================================================
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 第二步：初始化 Embedding 模型
// Embedding 模型负责把文本变成向量。向量可以理解为一串数字坐标，
// 语义越接近的文本，向量距离通常越近，后面 Milvus 就靠这个做相似度检索。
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
// 第三步：连接 Milvus 向量数据库
// Milvus 是专门存储和检索向量的数据库，这里假设本机已经启动了 Milvus 服务。
// ============================================================
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 把普通文本转换成向量。
 *
 * 后续“存储历史”和“检索历史”都会调用它，原因很简单：
 * Milvus 搜索的不是原始文字，而是 embedding 模型生成的向量。
 */
async function getEmbedding(text) {
  return embeddings.embedQuery(text);
}

/**
 * 从 Milvus 中检索与当前问题语义最接近的历史对话。
 *
 * @param {string} query 用户当前问题
 * @param {number} k 最多返回几条相关历史
 * @returns {Promise<Array>} Milvus 返回的相似历史记录
 */
async function retrieveRelevantConversations(query, k = 2) {
  try {
    // 先把用户问题向量化。只有同样处在“向量空间”里，才能和历史对话计算相似度。
    const queryVector = await getEmbedding(query);

    // 在 Milvus 里按余弦相似度搜索。余弦相似度更关注“方向”而不是“长度”，
    // 对文本语义向量很常用：方向越接近，语义通常越接近。
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryVector,
      limit: k,
      metric_type: MetricType.COSINE,
      output_fields: ['id', 'content', 'round', 'timestamp'],
    });

    return searchResult.results;
  } catch (error) {
    // 检索失败通常来自两类问题：Milvus 没启动，或者 collection / 字段结构没准备好。
    // 教学示例里直接返回空数组，让后续流程退化成普通对话，不把整个程序干崩。
    console.error('检索对话时出错:', error.message);
    return [];
  }
}

/**
 * 策略 3：检索式记忆（Retrieval Memory）
 *
 * 普通 Chat History 会把历史按时间顺序塞回模型，历史一长就会浪费 Token。
 * Retrieval Memory 的思路是：只找和当前问题最相关的历史，再放进 Prompt。
 */
async function retrievalMemoryDemo() {
  try {
    console.log('连接到 Milvus...');
    await client.connectPromise;
    console.log('已连接\n');
  } catch (error) {
    console.error('无法连接到 Milvus:', error.message);
    console.log('请确保 Milvus 服务正在运行（localhost:19530）');
    return;
  }

  // 这个 history 保存当前进程里的完整聊天消息，主要用于演示 LangChain 的消息历史对象。
  // 真正的“长期记忆”会在每轮对话后写入 Milvus。
  const history = new InMemoryChatMessageHistory();

  const conversations = [
    { input: '我之前提到的机器学习项目进展如何？' },
    { input: '我周末经常做什么？' },
    { input: '我的职业是什么？' },
  ];

  for (let i = 0; i < conversations.length; i++) {
    const { input } = conversations[i];
    const userMessage = new HumanMessage(input);

    console.log(`\n[第 ${i + 1} 轮对话]`);
    console.log(`用户: ${input}`);

    // 1. 先检索相关历史。注意：第一轮通常检索不到，因为数据库里还没有本示例写入的历史。
    console.log('\n【检索相关历史对话】');
    const retrievedConversations = await retrieveRelevantConversations(input, 2);

    let relevantHistory = '';
    if (retrievedConversations.length > 0) {
      // 把检索结果打印出来，方便学习者观察“问题”和“历史”的相似度关系。
      retrievedConversations.forEach((conv, idx) => {
        console.log(`\n[历史对话 ${idx + 1}] 相似度: ${conv.score.toFixed(4)}`);
        console.log(`轮次: ${conv.round}`);
        console.log(`内容: ${conv.content}`);
      });

      // 构建给模型看的历史上下文。这里保留轮次信息，是为了让模型知道历史发生的顺序。
      relevantHistory = retrievedConversations
        .map((conv, idx) => {
          return `[历史对话 ${idx + 1}]\n轮次: ${conv.round}\n${conv.content}`;
        })
        .join('\n\n━━━━━\n\n');
    } else {
      console.log('未找到相关历史对话');
    }

    // 2. 构建 Prompt。如果找到了相关历史，就把历史和当前问题一起交给模型；
    // 如果没找到，就退化成普通单轮问答。这个降级逻辑能让示例更稳，别动不动就炸。
    const contextMessages = relevantHistory
      ? [
          new SystemMessage('你是一个会参考相关历史对话回答问题的助手。请优先基于给定历史回答。'),
          new HumanMessage(`相关历史对话：\n${relevantHistory}\n\n用户问题: ${input}`),
        ]
      : [userMessage];

    // 3. 调用模型生成回答。
    console.log('\n【AI 回答】');
    const response = await model.invoke(contextMessages);

    // 同时保存到 LangChain 的内存历史，便于学习者理解“短期记忆”和“长期检索记忆”的区别。
    await history.addMessage(userMessage);
    await history.addMessage(response);

    // 4. 将当前对话写入 Milvus。下一轮提问时，它就可能被检索出来。
    const conversationText = `用户: ${input}\n助手: ${response.content}`;
    const convId = `conv_${Date.now()}_${i + 1}`;
    const convVector = await getEmbedding(conversationText);

    try {
      await client.insert({
        collection_name: COLLECTION_NAME,
        data: [
          {
            id: convId,
            vector: convVector,
            content: conversationText,
            round: i + 1,
            timestamp: new Date().toISOString(),
          },
        ],
      });
      console.log('已保存到 Milvus 向量数据库');
    } catch (error) {
      // 插入失败不影响当前回答展示，所以这里只警告。真实项目里应该记录日志并触发告警。
      console.warn('保存到向量数据库时出错:', error.message);
    }

    console.log(`助手: ${response.content}`);
  }
}

retrievalMemoryDemo().catch(console.error);
