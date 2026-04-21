/**
 * MCP Server 示例
 *
 * 基于 Model Context Protocol 实现的服务端，通过 stdio 与 MCP Client（如 Cursor）通信。
 * 提供工具（Tool）和资源（Resource）两种能力：
 *   - Tool: AI 可以主动调用的函数（如查询用户）
 *   - Resource: AI 可以读取的静态/动态数据（如使用指南文档）
 */

// McpServer: MCP 服务端核心类，负责注册工具/资源并处理客户端请求
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
// StdioServerTransport: 基于标准输入输出的传输层，Client 通过 stdin/stdout 与 Server 通信
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
// zod: 参数校验库，用于定义工具的输入参数结构
import { z } from 'zod';

// ============================================================
// 模拟数据库 - 实际项目中这里会连接真实数据库
// ============================================================
const database = {
  users: {
    '001': { id: '001', name: '张三', email: 'zhangsan@example.com', role: 'admin' },
    '002': { id: '002', name: '李四', email: 'lisi@example.com', role: 'user' },
    '003': { id: '003', name: '王五', email: 'wangwu@example.com', role: 'user' },
  },
};

// ============================================================
// 创建 MCP Server 实例
// name: 服务名称，Client 连接时会看到
// version: 服务版本号
// ============================================================
const server = new McpServer({
  name: 'my-mcp-server',
  version: '1.0.0',
});

// ============================================================
// 注册工具（Tool）
// 工具是 AI 可以主动调用的能力，AI 根据用户意图自动决定是否调用
// registerTool 三个参数：
//   1. 工具名称（唯一标识）
//   2. 工具描述和输入参数 Schema（AI 靠这个理解什么时候该调用）
//   3. 处理函数（实际执行逻辑）
// ============================================================
server.registerTool('query_user', {
  description: '查询数据库中的用户信息。输入用户 ID，返回该用户的详细信息（姓名、邮箱、角色）。',
  inputSchema: {
    // 用 zod 定义参数结构，AI 会按照这个 schema 传参
    userId: z.string().describe('用户 ID，例如: 001, 002, 003'),
  },
}, async ({ userId }) => {
  const user = database.users[userId];

  // 用户不存在时返回提示信息
  if (!user) {
    return {
      content: [
        {
          type: 'text',
          text: `用户 ID ${userId} 不存在。可用的 ID: 001, 002, 003`,
        },
      ],
    };
  }

  // 返回格式化的用户信息，content 数组是 MCP 协议规定的返回结构
  return {
    content: [
      {
        type: 'text',
        text: `用户信息：\n- ID: ${user.id}\n- 姓名: ${user.name}\n- 邮箱: ${user.email}\n- 角色: ${user.role}`,
      },
    ],
  };
});

// ============================================================
// 注册资源（Resource）
// 资源是 AI 可以读取的数据，类似"文档"的概念
// 与工具的区别：工具是"做事"，资源是"读数据"
// registerResource 四个参数：
//   1. 资源名称（显示用）
//   2. 资源 URI（唯一标识，Client 通过 URI 访问）
//   3. 资源元信息（描述、MIME 类型等）
//   4. 处理函数（返回资源内容）
// ============================================================
server.registerResource('使用指南', 'docs://guide', {
  description: 'MCP Server 使用文档',
  mimeType: 'text/plain',
}, async () => {
  return {
    contents: [
      {
        uri: 'docs://guide',
        mimeType: 'text/plain',
        text: `MCP Server 使用指南

功能：提供用户查询等工具。

使用：在 Cursor 等 MCP Client 中通过自然语言对话，Cursor 会自动调用相应工具。`,
      },
    ],
  };
});

// ============================================================
// 启动服务
// 1. 创建 stdio 传输层（通过标准输入输出通信）
// 2. 连接 Server 与 Transport，开始监听请求
// ============================================================
const transport = new StdioServerTransport();
await server.connect(transport);
