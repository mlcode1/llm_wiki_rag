"""
LLM Wiki + RAG 混合系统
=======================
结合本体知识库和 RAG 检索增强生成，提供智能问答能力。

核心组件:
  - config: 配置管理（参考 flask_chat .env）
  - core: 核心引擎（本体加载、图谱存储、向量索引）
  - services: 服务层（RAG 检索、LLM 调用、知识摄入）
"""

__version__ = "0.1.0"
