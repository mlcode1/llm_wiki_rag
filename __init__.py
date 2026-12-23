"""
LLM Wiki + RAG 混合系统
=======================
结合 Wiki 文档知识库和 RAG 检索增强生成，提供智能问答能力。

核心组件:
  - config: 配置管理（参考 flask_chat .env）
  - core: 核心引擎（混合知识库、RAG 检索、LLM 调用）
  - services: 服务层（整合 KB + RAG + LLM）
"""

__version__ = "0.1.0"
