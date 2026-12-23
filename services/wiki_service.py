"""
Wiki 服务
=========
整合 Wiki 文档知识库和 RAG，提供智能问答能力。
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import Config
from ..core.hybrid_kb import HybridKB
from ..core.llm_client import LLMClient

# 项目根目录（llm_wiki_rag/）
_PROJECT_ROOT = str(Path(__file__).parent.parent)


def _resolve_path(path: str) -> str:
    """将相对路径解析为基于项目根目录的绝对路径"""
    if os.path.isabs(path):
        return path
    return os.path.join(_PROJECT_ROOT, path)


class WikiService:
    """Wiki 服务管理器"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化 Wiki 服务。

        Args:
            config_path: 配置文件路径
        """
        self.config = Config(config_path)
        self.kb = HybridKB(config_path)
        self.llm = LLMClient(self.config.llm_config)
        self._initialized = False

    def initialize(self, load_existing: bool = True):
        """
        初始化服务（加载或构建知识库）。

        Args:
            load_existing: 是否加载已有知识库
        """
        if self._initialized:
            return

        store_dir = self.config.kb_config["store_dir"]
        # 解析为绝对路径
        if not os.path.isabs(store_dir):
            store_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), store_dir)
        # 检查知识库是否已构建（kb_data.json + chroma_db 目录）
        kb_data_path = os.path.join(store_dir, "kb_data.json")
        chroma_path = os.path.join(store_dir, "chroma_db")
        if load_existing and os.path.exists(kb_data_path) and os.path.isdir(chroma_path):
            print(f"Loading existing knowledge base from {store_dir}...")
            self.kb.load_kb_store()
        else:
            print("Building knowledge base from data...")
            wiki_dir = self.config.kb_config["wiki_dir"]
            if not os.path.isabs(wiki_dir):
                wiki_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), wiki_dir)
            if os.path.exists(wiki_dir):
                stats = self.kb.build_from_data(data_dir=wiki_dir)
                print(f"Ingested {stats.get('files', 0)} files, "
                      f"{stats.get('chunks', 0)} chunks")
                self.kb.save_kb_store()
            else:
                print(f"Warning: Wiki directory not found: {wiki_dir}")

        self._initialized = True
        print(self.kb.summary())

    def ask(self, question: str, use_llm: bool = True) -> Dict[str, Any]:
        """
        自然语言问答。

        Args:
            question: 问题文本
            use_llm: 是否使用 LLM 生成答案

        Returns:
            包含答案、置信度、相关实体等信息的字典
        """
        if not self._initialized:
            self.initialize()

        # 先从知识库查询
        kb_result = self.kb.ask(question)

        if not use_llm:
            return kb_result

        # 使用 LLM 增强答案
        context = self._build_context(kb_result)
        llm_answer = self.llm.ask_with_context(question, context)

        return {
            "question": question,
            "answer": llm_answer,
            "confidence": kb_result.get("confidence", 0.0),
            "kb_triples": kb_result.get("triples", []),
            "mode": "llm_enhanced",
        }

    def query_entity(self, name: str, entity_type: Optional[str] = None) -> Dict[str, Any]:
        """
        实体查询。

        Args:
            name: 实体名称
            entity_type: 实体类型过滤

        Returns:
            查询结果
        """
        if not self._initialized:
            self.initialize()
        return self.kb.query_entity(name, entity_type)

    def query_relation(
        self, entity: str, relation: str, target_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        关系查询。

        Args:
            entity: 源实体名称
            relation: 关系类型
            target_type: 目标实体类型过滤

        Returns:
            查询结果
        """
        if not self._initialized:
            self.initialize()
        return self.kb.query_relation(entity, relation, target_type)

    def add_document(self, file_path: str):
        """
        添加新文档到知识库。

        Args:
            file_path: 文档路径
        """
        if not self._initialized:
            self.initialize(load_existing=False)

        stats = self.kb.build_from_data(data_dir=file_path)
        self.kb.save_kb_store()
        print(f"Added document: {file_path}")
        print(f"  Chunks: {stats.get('chunks', 0)}")

    def _build_context(self, kb_result: Dict[str, Any]) -> str:
        """从知识库结果构建 LLM 上下文"""
        lines = []

        if kb_result.get("answer"):
            lines.append(f"知识库检索结果:\n{kb_result['answer']}")

        if kb_result.get("triples"):
            lines.append("\n相关三元组:")
            for triple in kb_result["triples"][:5]:
                lines.append(f"  - {triple}")

        if kb_result.get("explanation"):
            lines.append(f"\n推理过程: {kb_result['explanation']}")

        return "\n".join(lines) if lines else "未找到相关信息。"
