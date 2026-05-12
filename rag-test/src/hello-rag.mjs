/**
 * RAG (Retrieval-Augmented Generation) 检索增强生成 示例
 *
 * RAG 的核心思路：
 *   1. 把文档切成小块，用 Embedding 模型转成向量存起来（知识库）
 *   2. 用户提问时，先把问题也转成向量，去知识库里找最相关的几段文档
 *   3. 把找到的文档塞进 Prompt 里，让 LLM 基于这些"上下文"回答问题
 *
 * 好处：LLM 本身没见过你的私有数据，但通过 RAG 可以回答关于私有数据的问题
 *
 * 本示例使用 LangChain 实现一个最简单的 RAG 流程：
 *   - Embedding: 通义千问的文本向量化模型
 *   - VectorStore: 内存向量数据库（MemoryVectorStore）
 *   - LLM: 通义千问大模型
 */

import 'dotenv/config';
// ChatOpenAI: LLM 对话模型，用于最终根据上下文生成回答
// OpenAIEmbeddings: 文本向量化模型，把文字转成数字向量（一组浮点数）
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
// Document: LangChain 的文档对象，包含 pageContent（内容）和 metadata（元数据）
import { Document } from '@langchain/core/documents';
// MemoryVectorStore: 内存中的向量数据库，适合小规模数据和学习使用
// 生产环境一般用 Pinecone、Milvus、Chroma 等持久化向量数据库
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory';

// ============================================================
// 第一步：初始化 LLM（大语言模型）
// 这个模型负责最后一步——根据检索到的文档回答问题
// ============================================================
const model = new ChatOpenAI({
  temperature: 0, // 0 = 回答更确定、更稳定，不搞随机创作
  model: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 第二步：初始化 Embedding 模型（文本向量化模型）
// 这个模型负责把文字转成向量（一组浮点数），用于计算文本之间的相似度
// 比如 "踢足球" 和 "足球比赛" 的向量会很接近，和 "画画" 的向量就离得远
// ============================================================
const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.DASHSCOPE_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME, // embedding 模型和聊天模型是不同的模型
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 第三步：准备文档数据（知识库的原始素材）
// 每个 Document 包含：
//   - pageContent: 文本内容（会被 embedding 模型转成向量）
//   - metadata: 元数据（不参与向量化，但检索时可以一起返回，用于过滤或展示）
// 实际项目中，这些数据通常来自 PDF、网页、数据库等，需要先做"文档切片"
// ============================================================
const documents = [
  new Document({
    pageContent: `老王是镇上五金店的老板，四十出头，手上全是老茧，却写得一手漂亮的代码。白天他卖扳手螺丝刀，晚上他打开老旧的笔记本电脑，沉浸在Python和JavaScript的世界里。镇上没人知道他的另一面，只觉得这个暴脾气的五金店老板总是嘟嘟囔囔骂街。`,
    metadata: {
      chapter: 1,
      character: '老王',
      type: '角色介绍',
      mood: '日常',
    },
  }),
  new Document({
    pageContent: `小陈是刚从大学毕业的计算机专业学生，满怀热情地回到小镇创业，想开一家智能农业公司。他技术底子薄，写代码总是报错，但胜在脑子灵活、不怕吃苦。一次偶然的机会，他去五金店买工具，看到老王屏幕上的VS Code界面，震惊得下巴都要掉了。`,
    metadata: {
      chapter: 2,
      character: '小陈',
      type: '角色介绍',
      mood: '惊讶',
    },
  }),
  new Document({
    pageContent: `小陈壮着胆子问老王能不能教他写代码。老王瞪了他一眼："你那代码写得跟狗啃的一样，变量名用拼音缩写，缩进一会儿Tab一会儿空格，看着就来气！"小陈被骂得一愣一愣的，但老王骂完还是拉了把椅子过来："坐下，我给你看看哪里有问题。"`,
    metadata: {
      chapter: 3,
      character: '老王和小陈',
      type: '师徒情节',
      mood: '暴躁但温暖',
    },
  }),
  new Document({
    pageContent: `从那天起，每天晚上关店后，老王就教小陈写代码。老王的教学方式很特别——先骂一顿，再耐心讲原理。"你这个SB函数写了200行，知道什么叫单一职责原则吗？一个函数就干一件事！"小陈被骂得多了，代码质量反而突飞猛进。他学会了SOLID原则、设计模式，还学会了老王最推崇的KISS原则——简单就是王道。`,
    metadata: {
      chapter: 4,
      character: '老王和小陈',
      type: '成长情节',
      mood: '励志',
    },
  }),
  new Document({
    pageContent: `三个月后，小陈的智能农业系统初版完成了。传感器数据采集、自动灌溉控制、天气预警，全部跑通。老王检查完代码后难得没骂人，只是点了根烟说："还行，不算太烂。"小陈知道，这已经是老王最高的评价了。那天晚上，老王破天荒请小陈喝了顿酒，还把自己珍藏多年的编程书送给了他。`,
    metadata: {
      chapter: 5,
      character: '老王和小陈',
      type: '高潮转折',
      mood: '感动',
    },
  }),
  new Document({
    pageContent: `小陈的公司慢慢做大了，从一个小镇扩展到了整个县。他雇了几个程序员，但代码评审的标准全是老王教的那一套——变量名要有意义、函数不超过20行、注释写清楚为什么而不是写什么。新来的程序员都说小陈的代码评审太严格了，小陈笑着说："你们应该庆幸没被老王骂过。"`,
    metadata: {
      chapter: 6,
      character: '小陈',
      type: '发展情节',
      mood: '成就感',
    },
  }),
  new Document({
    pageContent: `老王依然在镇上开着他的五金店，依然每天嘟嘟囔囔骂街。但现在他的电脑上多了一个远程协作窗口，时不时帮小陈的团队审查代码架构。有人问老王为什么不去小陈公司上班，老王翻了个白眼："我一个卖扳手的，去写代码像什么话？再说了，这五金店离了我，那些SB螺丝钉谁来卖？"说完他转头继续敲代码，屏幕上是一个优雅的微服务架构图。`,
    metadata: {
      chapter: 7,
      character: '老王',
      type: '尾声',
      mood: '温馨幽默',
    },
  }),
];

// ============================================================
// 第四步：构建向量数据库
// fromDocuments 做了两件事：
//   1. 调用 embedding 模型，把每个 document 的 pageContent 转成向量
//   2. 把向量和原始文档一起存入 MemoryVectorStore
// 这一步之后，每段文字都变成了一组数字，可以用数学方法算"距离"了
// ============================================================
const vectorStore = await MemoryVectorStore.fromDocuments(
  documents,
  embeddings,
);

// ============================================================
// 第五步：创建检索器（Retriever）
// retriever 是对 vectorStore 的封装，调用 invoke(question) 就能返回最相关的文档
// k: 3 表示每次检索返回最相关的 3 篇文档
// ============================================================
const retriever = vectorStore.asRetriever({ k: 3 });

// 准备要提问的问题列表
const questions = [
  '老王是怎么教小陈写代码的？',
  '小陈的智能农业公司后来怎么样了？',
];

// ============================================================
// 第六步：对每个问题执行 RAG 流程
// 完整流程：问题 → 向量化 → 检索相关文档 → 拼接 Prompt → LLM 生成回答
// ============================================================
for (const question of questions) {
  console.log('='.repeat(80));
  console.log(`问题: ${question}`);
  console.log('='.repeat(80));

  // 6.1 检索：把问题转成向量，在向量库中找最相似的 k 篇文档
  const retrievedDocs = await retriever.invoke(question);

  // 6.2 获取相似度评分（retriever 本身不返回分数，需要用 similaritySearchWithScore）
  // 分数越小表示距离越近（越相似），用 1 - score 转换成"相似度"更直观
  const scoredResults = await vectorStore.similaritySearchWithScore(question, 3);

  // 6.3 打印检索结果，看看 RAG 找到了哪些文档
  console.log('\n【检索到的文档及相似度评分】');
  retrievedDocs.forEach((doc, i) => {
    // 把 retriever 返回的文档和 scoredResults 对应起来，找到评分
    const scoredResult = scoredResults.find(([scoredDoc]) =>
      scoredDoc.pageContent === doc.pageContent
    );
    const score = scoredResult ? scoredResult[1] : null;
    const similarity = score !== null ? (1 - score).toFixed(4) : 'N/A';

    console.log(`\n[文档 ${i + 1}] 相似度: ${similarity}`);
    console.log(`内容: ${doc.pageContent}`);
    console.log(`元数据: 章节=${doc.metadata.chapter}, 角色=${doc.metadata.character}, 类型=${doc.metadata.type}, 心情=${doc.metadata.mood}`);
  });

  // 6.4 构建 Prompt：把检索到的文档拼成上下文，塞进 prompt 模板
  // 这就是 RAG 的核心——用检索到的真实数据"增强"LLM 的回答能力
  const context = retrievedDocs
    .map((doc, i) => `[片段${i + 1}]\n${doc.pageContent}`)
    .join('\n\n━━━━━\n\n');

  const prompt = `你是一个讲程序员故事的说书人，说话风格接地气、幽默。基于以下故事片段回答问题，语言要生动有趣，带点江湖气。如果故事中没有提到，就说"这段故事里还没讲到这茬儿"。

    故事片段:
    ${context}

    问题: ${question}

    说书人的回答:`;

  // 6.5 调用 LLM 生成最终回答
  console.log('\n【AI 回答】');
  const response = await model.invoke(prompt);
  console.log(response.content);
  console.log('\n');
}
