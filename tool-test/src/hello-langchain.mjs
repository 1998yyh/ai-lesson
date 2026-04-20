import 'dotenv/config';
import { ChatOpenAI } from '@langchain/openai';

const model = new ChatOpenAI({
  modelName: "qwen3-coder-next",
  apiKey: process.env.DASHSCOPE_API_KEY,
  configuration: {
    baseURL: process.env.DASHSCOPE_BASE_URL,
  },
});

const response = await model.invoke("介绍下自己");
console.log(response.content);