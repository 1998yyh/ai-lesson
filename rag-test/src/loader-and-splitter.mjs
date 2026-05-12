/**
 * RAG 进阶示例 —— 网页加载 + 文档分割 + 向量检索
 *
 * 与 hello-rag.mjs 的区别：
 *   - hello-rag 的文档是手动写死的几段文字
 *   - 这个示例从真实网页抓取内容，再用 TextSplitter 自动切片
 *
 * 完整流程：
 *   1. Loader: 用 Cheerio 从掘金文章页面抓取正文内容
 *   2. Splitter: 把长文档按中文标点切成小块（每块约 500 字）
 *   3. Embedding: 把每个小块转成向量，存入内存向量数据库
 *   4. Retriever: 用户提问时，检索最相关的文档片段
 *   5. LLM: 把检索到的片段塞进 Prompt，让大模型生成回答
 *
 * 为什么要切片？
 *   - LLM 的上下文窗口有限，一篇长文全塞进去可能超限
 *   - 切片后只检索最相关的几段，既省 token 又提高回答质量
 *   - Embedding 模型对短文本的向量化效果更好
 */

import 'dotenv/config';
// cheerio: Node.js 端的 jQuery 实现，用于解析 HTML
import 'cheerio';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
// RecursiveCharacterTextSplitter: 递归字符文本分割器
// "递归"的意思是：先尝试用第一个分隔符切，切出来的块如果还是太大，再用第二个分隔符继续切
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory';
// CheerioWebBaseLoader: 用 cheerio 加载网页内容的文档加载器
// 它会发起 HTTP 请求获取 HTML，然后用 CSS 选择器提取指定内容
import { CheerioWebBaseLoader } from '@langchain/community/document_loaders/web/cheerio';

// ============================================================
// 初始化 LLM 和 Embedding 模型（和 hello-rag 一样）
// ============================================================
const model = new ChatOpenAI({
  temperature: 0,
  model: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.DASHSCOPE_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  batchSize: 10, // DashScope embedding 接口限制每批最多 10 条，超过就 400 报错
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 第一步：加载文档（Loader）
// CheerioWebBaseLoader 会抓取网页 HTML，用 selector 提取指定元素的文本
// 这里提取掘金文章页面中 .main-area 下所有 <p> 标签的内容
// ============================================================
const cheerioLoader = new CheerioWebBaseLoader(
  'https://juejin.cn/post/7631414213614256128',
  {
    selector: '.main-area p', // CSS 选择器，只提取正文段落
  },
);

const documents = await cheerioLoader.load();

// 网页正文通常会被合并成一个 Document 对象
console.assert(documents.length === 1);
console.log(`Total characters: ${documents[0].pageContent.length}`);

// ============================================================
// 第二步：文档分割（Splitter）
// 为什么要分割？一篇几千字的文章直接做 embedding 效果差，
// 切成小块后每块语义更集中，检索精度更高
//
// RecursiveCharacterTextSplitter 参数说明：
//   - chunkSize: 每个分块的最大字符数（不是 token 数）
//   - chunkOverlap: 相邻块之间重叠的字符数，防止关键信息被切断
//   - separators: 切割优先级，先按句号切，切不动再按感叹号，以此类推
// ============================================================
const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,           // 每个分块的字符数
  chunkOverlap: 50,         // 分块之间的重叠字符数
  separators: ['。', '！', '？'], // 分割符，优先使用段落分隔
});

// splitDocuments 会保留原始 Document 的 metadata，并自动添加分块位置信息
const splitDocuments = await textSplitter.splitDocuments(documents);

console.log(`文档分割完成，共 ${splitDocuments.length} 个分块\n`);

// ============================================================
// 第三步：向量化 + 存储（和 hello-rag 一样）
// 把所有分块转成向量，存入内存向量数据库
// ============================================================
console.log('正在创建向量存储...');
const vectorStore = await MemoryVectorStore.fromDocuments(
  splitDocuments,
  embeddings,
);
console.log('向量存储创建完成\n');

// ============================================================
// 第四步：创建检索器，k=2 表示每次返回最相关的 2 个分块
// ============================================================
const retriever = vectorStore.asRetriever({ k: 3 });

const questions = [
  '大模型如何生成 Token',
];

// ============================================================
// 第五步：RAG 流程——检索 + 生成
// ============================================================
for (const question of questions) {
  console.log('='.repeat(80));
  console.log(`问题: ${question}`);
  console.log('='.repeat(80));

  // 5.1 检索最相关的文档片段
  const retrievedDocs = await retriever.invoke(question);

  // 5.2 获取带相似度评分的结果（用于展示检索质量）
  const scoredResults = await vectorStore.similaritySearchWithScore(question, 2);

  // 5.3 打印检索结果，直观看到 RAG 找到了哪些片段
  console.log('\n【检索到的文档及相似度评分】');
  retrievedDocs.forEach((doc, i) => {
    const scoredResult = scoredResults.find(([scoredDoc]) =>
      scoredDoc.pageContent === doc.pageContent
    );
    const score = scoredResult ? scoredResult[1] : null;
    const similarity = score !== null ? (1 - score).toFixed(4) : 'N/A';

    console.log(`\n[文档 ${i + 1}] 相似度: ${similarity}`);
    console.log(`内容: ${doc.pageContent}`);
    if (doc.metadata && Object.keys(doc.metadata).length > 0) {
      console.log('元数据:', doc.metadata);
    }
  });

  // 5.4 拼接 Prompt：把检索到的片段作为上下文塞进去
  const context = retrievedDocs
    .map((doc, i) => `[片段${i + 1}]\n${doc.pageContent}`)
    .join('\n\n━━━━━\n\n');

  const prompt = `你是一个文章辅助阅读助手，根据文章内容来解答：

  文章内容：
  ${context}

  问题: ${question}

  你的回答:`;

  // 5.5 调用 LLM 生成回答
  console.log('\n【AI 回答】');
  const response = await model.invoke(prompt);
  console.log(response.content);
  console.log('\n');
}
