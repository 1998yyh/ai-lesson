/**
 * PromptTemplate 基础示例：用模板生成结构化提示词
 *
 * 这个文件演示 LangChain 里 PromptTemplate 的最基础用法：
 *   1. 先把一段可复用的 Prompt 写成模板，变量位置用 {变量名} 占位
 *   2. 再用 format() 把真实业务数据填进去，得到最终发给模型的提示词
 *   3. 最后把格式化后的 Prompt 交给通义千问模型，让模型生成一份 Markdown 周报
 *
 * 对初学者来说，PromptTemplate 的价值不是“少写几行字符串拼接”，
 * 而是把“提示词结构”和“业务数据”拆开，后面维护、复用、调试都会更清楚。
 */

import 'dotenv/config';
import { PromptTemplate } from '@langchain/core/prompts';
import { ChatOpenAI } from '@langchain/openai';

// ============================================================
// 第一步：初始化 LLM（大语言模型）
// ============================================================

// 本项目虽然使用的是 ChatOpenAI 这个类，但底层并不是直接访问 OpenAI，
// 而是通过 DashScope 提供的 OpenAI 兼容接口调用通义千问。
// 这样做的好处是：LangChain 代码保持统一，实际模型供应商可以通过环境变量切换。
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME,
  apiKey: process.env.DASHSCOPE_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

// ============================================================
// 第二步：定义提示词模板
// ============================================================

// PromptTemplate.fromTemplate() 会把字符串里的 {company_name}、{team_name}
// 这些占位符识别成变量。后面调用 format() 时，必须传入对应字段。
//
// 这种写法比手动用字符串拼接更安全：
//   - 模板结构集中在一起，方便调整提示词策略
//   - 业务数据集中在 format() 参数里，方便替换成接口、数据库或表单输入
//   - 少写一堆 “+ '\n' +”，代码可读性不会被字符串拼接搞得稀碎
const weeklyReportTemplate = PromptTemplate.fromTemplate(`
你是一名严谨但不失人情味的工程团队负责人，需要根据本周数据写一份周报。

公司名称：{company_name}
部门名称：{team_name}
直接汇报对象：{manager_name}
本周时间范围：{week_range}

本周团队核心目标：
{team_goal}

本周开发数据（Git 提交 / Jira 任务）：
{dev_activities}

请根据以上信息生成一份【Markdown 周报】，要求：
- 有简短的整体 summary（两三句话）
- 有按模块/项目拆分的小结
- 用一个 Markdown 表格列出关键指标（字段示例：模块 / 亮点 / 风险 / 下周计划）
- 语气专业但有一点人情味，适合作为给老板和团队抄送的周报。
`);

// ============================================================
// 第三步：把真实数据填进模板，得到最终 Prompt
// ============================================================

// 这里的示例数据先写死，方便学习者直接运行观察效果。
// 真实业务里，这些字段通常来自：数据库、项目管理系统、Git 统计、接口请求等。
const prompt = await weeklyReportTemplate.format({
  company_name: '星航科技',
  team_name: '数据智能平台组',
  manager_name: '刘总',
  week_range: '2025-03-10 ~ 2025-03-16',
  team_goal: '完成用户画像服务的灰度上线，并验证核心指标是否达标。',
  dev_activities:
    '- 阿兵：完成用户画像服务的 Canary 发布与回滚脚本优化，提交 27 次，相关任务：DATA-321 / DATA-335\n'
    + '- 小李：接入埋点数据，打通埋点 → Kafka → DWD → 画像服务的全链路，提交 22 次\n'
    + '- 小赵：完善画像服务的告警与 Dashboard，新增 8 个告警规则，提交 15 次\n'
    + '- 小周：配合产品输出 A/B 实验报表，支持 3 条对外汇报用数据',
});

console.log('格式化后的提示词:');
console.log(prompt);

// ============================================================
// 第四步：把 Prompt 发给模型，并用流式方式打印结果
// ============================================================

// stream() 会把模型回答拆成一小段一小段返回。
// 这在聊天应用里很常见：用户不需要等完整回答生成完，界面可以边生成边显示。
const stream = await model.stream(prompt);

console.log('\nAI 回答:');
for await (const chunk of stream) {
  process.stdout.write(chunk.content);
}
