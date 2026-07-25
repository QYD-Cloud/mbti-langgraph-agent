# 🧠 MBTI 人格感知多 Agent 对话辅助系统

[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-blue)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> 基于 **LangGraph 多智能体架构** 的 MBTI 人格感知社交对话辅助系统，支持混合 RAG、多轮投票机制、CP 风格标注，用于 AI Agent 岗位求职展示。

## ✨ 特性

- **多 Agent 协作**：意图识别、人格分析、情绪/态度/兴趣分析、回复生成分别由独立 Agent 完成
- **混合 RAG**：Chroma 向量检索 + Neo4j 知识图谱（共享策略相似人格）
- **多轮投票机制**：累积对话轮次，动态更新 MBTI 类型与置信度
- **个性化回复**：根据人格、情绪、态度生成三条优先级回复（最佳/备选/探索），支持 CP 官配标注
- **会话持久化**：基于 LangGraph Checkpoint 的多轮对话状态管理
- **Web 界面**：FastAPI + 内嵌前端，雷达图可视化，策略溯源
- **单次响应 < 5s**：并行异步调用 LLM 分析情绪/态度/兴趣，优化延迟

## 🎥 效果演示

![对话分析示例](screenshots/demo1.png)
*多轮对话分析：MBTI 类型、情绪、兴趣度、雷达图、回复建议*

![CP 标注与策略溯源](screenshots/demo2.png)
*官配 CP 标注与策略溯源展示*

## 🧱 系统架构
用户输入
│
▼
意图识别 Agent ──→ 人格分类 Agent (LLM API / 本地模型)
│ │
▼ ▼
情绪分析 Agent ◄─── 态度分析 Agent (并行异步)
│
▼
兴趣度分析 Agent
│
▼
策略检索 Agent (混合 RAG: Chroma 向量 + Neo4j 知识图谱)
│
▼
回复生成 Agent (三条优先级回复 + CP 风格)
│
▼
Web 响应 (JSON → 雷达图/策略溯源/可点击回复)
![系统主界面](https://github.com/QYD-Cloud/mbti-langgraph-agent/blob/main/screenshots/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-05-22%20194803.png?raw=true)
