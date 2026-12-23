"""
混合知识库引擎
==============
纯 RAG 知识库：文档分块 + BM25 检索 + ChromaDB 向量检索 + RRF 融合。
不依赖任何本体引擎。

核心功能:
  - 从 data/documents 读取 Markdown/文本文件
  - 自动分块并构建 BM25 倒排索引 + ChromaDB 向量索引
  - 提供混合查询接口（BM25 + 向量 + RRF 融合）
  - 索引持久化到 kb_store/
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from ..config import Config
from .rag_engine import RAGEngine

logger = logging.getLogger(__name__)

# 项目根目录（llm_wiki_rag/）
_PROJECT_ROOT = str(Path(__file__).parent.parent)


class HybridKB:
    """混合知识库管理器（纯 RAG，无本体依赖）"""

    def __init__(self, config_path: Optional[str] = None):
        self.config = Config(config_path)
        self.kb_config = self.config.kb_config
        self.rag_config = self.config.rag_config
        self.embedding_config = self.config.embedding_config
        self._project_root = _PROJECT_ROOT

        self.rag = RAGEngine(self.rag_config)
        self._documents: List[Dict[str, Any]] = []
        self._bm25_index: Optional[Dict[str, Any]] = None
        self._chunks: List[Dict[str, Any]] = []

        # ChromaDB 相关
        self._chroma_client = None
        self._collection = None
        self._embedding_client = None

    def _resolve_path(self, path: str) -> str:
        """将相对路径解析为基于项目根目录的绝对路径"""
        if os.path.isabs(path):
            return path
        return os.path.join(self._project_root, path)

    # ------------------------------------------------------------------ #
    #                     ChromaDB 初始化                                  #
    # ------------------------------------------------------------------ #

    def _get_chroma_collection(self):
        """延迟初始化 ChromaDB collection"""
        if self._collection is None:
            import chromadb
            store_dir = self._resolve_path(self.kb_config["store_dir"])
            chroma_dir = os.path.join(store_dir, "chroma_db")
            os.makedirs(chroma_dir, exist_ok=True)

            self._chroma_client = chromadb.PersistentClient(path=chroma_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name="wiki_chunks",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    # ------------------------------------------------------------------ #
    #                     Embedding 客户端                                #
    # ------------------------------------------------------------------ #

    def _get_embedding_client(self):
        """延迟初始化 OpenAI 兼容的 embedding 客户端"""
        if self._embedding_client is None:
            try:
                from openai import OpenAI
                self._embedding_client = OpenAI(
                    api_key=self.embedding_config.get("api_key") or "ollama",
                    base_url=self.embedding_config.get("base_url"),
                )
            except ImportError:
                raise ImportError("openai package is required: pip install openai")
        return self._embedding_client

    def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        批量生成文本嵌入向量。

        Args:
            texts: 文本列表

        Returns:
            嵌入向量列表
        """
        if not texts:
            return []

        client = self._get_embedding_client()
        model = self.embedding_config.get("model", "text-embedding-3-small")

        # 分批处理，每批最多 100 条
        all_embeddings = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = client.embeddings.create(model=model, input=batch)
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                logger.error(f"Embedding generation failed for batch {i}: {e}")
                # 降级：用零向量占位
                dim = self.embedding_config.get("dim", 4096)
                all_embeddings.extend([[0.0] * dim] * len(batch))

        return all_embeddings

    def _generate_query_embedding(self, text: str) -> List[float]:
        """生成单条查询文本的嵌入向量"""
        results = self._generate_embeddings([text])
        return results[0] if results else []

    # ------------------------------------------------------------------ #
    #                        数据摄入                                     #
    # ------------------------------------------------------------------ #

    def build_from_data(
        self,
        data_dir: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        从数据目录构建知识库。

        Args:
            data_dir: 文档目录，默认使用配置中的 wiki_dir

        Returns:
            摄入统计信息
        """
        if data_dir is None:
            data_dir = self.kb_config["wiki_dir"]
        data_dir = self._resolve_path(data_dir)

        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data path not found: {data_dir}")

        files_ingested = 0
        total_chunks = 0

        if os.path.isfile(data_dir):
            files_ingested, total_chunks = self._ingest_file(data_dir)
        elif os.path.isdir(data_dir):
            for fname in sorted(os.listdir(data_dir)):
                fpath = os.path.join(data_dir, fname)
                if os.path.isfile(fpath) and self._is_text_file(fname):
                    f, c = self._ingest_file(fpath)
                    files_ingested += f
                    total_chunks += c

        # 构建 BM25 索引
        if self._chunks:
            self._bm25_index = self.rag.build_bm25_index(self._chunks)

        # 构建 ChromaDB 向量索引
        if self._chunks:
            print(f"  Generating embeddings for {len(self._chunks)} chunks...")
            texts = [c["content"] for c in self._chunks]
            embeddings = self._generate_embeddings(texts)

            # 写入 ChromaDB
            collection = self._get_chroma_collection()
            ids = [c["id"] for c in self._chunks]
            metadatas = [{"doc_id": c["doc_id"], "chunk_index": c["chunk_index"]} for c in self._chunks]

            # ChromaDB upsert 避免重复 id 报错
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            print(f"  Vector index built: {collection.count()} vectors in ChromaDB")

        return {
            "files": files_ingested,
            "chunks": total_chunks,
            "documents": len(self._documents),
            "vectors": len(self._chunks),
        }

    def _ingest_file(self, file_path: str) -> Tuple[int, int]:
        """摄入单个文件，返回 (files_count, chunks_count)"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception:
            return 0, 0

        if not content.strip():
            return 0, 0

        doc_id = os.path.basename(file_path)
        self._documents.append({"id": doc_id, "path": file_path})

        chunks = self.rag.chunk_text(content)
        for i, chunk in enumerate(chunks):
            self._chunks.append({
                "id": f"{doc_id}::chunk_{i}",
                "content": chunk,
                "doc_id": doc_id,
                "chunk_index": i,
            })

        return 1, len(chunks)

    @staticmethod
    def _is_text_file(filename: str) -> bool:
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        return ext in ("md", "txt", "rst", "csv", "json", "yaml", "yml", "html")

    # ------------------------------------------------------------------ #
    #                        持久化                                       #
    # ------------------------------------------------------------------ #

    def save_kb_store(self, store_dir: Optional[str] = None):
        """保存知识库到磁盘"""
        if store_dir is None:
            store_dir = self.kb_config["store_dir"]
        store_dir = self._resolve_path(store_dir)
        os.makedirs(store_dir, exist_ok=True)

        # 保存文档元数据和分块
        data = {
            "documents": self._documents,
            "chunks": self._chunks,
        }
        with open(os.path.join(store_dir, "kb_data.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # 保存 BM25 索引（postings 中的 tuple 需要转为 list）
        if self._bm25_index:
            idx = dict(self._bm25_index)
            idx["postings"] = {
                k: [list(v) if isinstance(v, tuple) else v for v in vals]
                for k, vals in idx.get("postings", {}).items()
            }
            with open(os.path.join(store_dir, "bm25_index.json"), "w", encoding="utf-8") as f:
                json.dump(idx, f, ensure_ascii=False)

        # ChromaDB 自带持久化，无需额外保存

    def load_kb_store(self, store_dir: Optional[str] = None):
        """加载已构建的知识库"""
        if store_dir is None:
            store_dir = self.kb_config["store_dir"]
        store_dir = self._resolve_path(store_dir)

        data_path = os.path.join(store_dir, "kb_data.json")
        bm25_path = os.path.join(store_dir, "bm25_index.json")

        if os.path.exists(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._documents = data.get("documents", [])
            self._chunks = data.get("chunks", [])

        if os.path.exists(bm25_path):
            with open(bm25_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            # 恢复 postings 中的 list → tuple
            idx["postings"] = {
                k: [tuple(v) if isinstance(v, list) else v for v in vals]
                for k, vals in idx.get("postings", {}).items()
            }
            self._bm25_index = idx

        # ChromaDB 通过 PersistentClient 自动加载，无需手动恢复

    # ------------------------------------------------------------------ #
    #                     向量检索                                        #
    # ------------------------------------------------------------------ #

    def _vector_search(
        self, query_embedding: List[float], top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """
        ChromaDB 余弦相似度向量检索。

        Args:
            query_embedding: 查询向量
            top_k: 返回结果数量

        Returns:
            [(chunk_id, score), ...] 按分数降序
        """
        if not query_embedding:
            return []

        collection = self._get_chroma_collection()
        if collection.count() == 0:
            return []

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
        )

        scores = []
        if results and results["ids"] and results["distances"]:
            for chunk_id, distance in zip(results["ids"][0], results["distances"][0]):
                # ChromaDB cosine distance → similarity: sim = 1 - distance
                similarity = 1.0 - distance
                scores.append((chunk_id, similarity))

        return scores

    # ------------------------------------------------------------------ #
    #                        查询接口                                     #
    # ------------------------------------------------------------------ #

    def ask(self, question: str) -> Dict[str, Any]:
        """
        自然语言问答（纯检索，不含 LLM 生成）。

        Returns:
            {"answer": str, "triples": [...], "confidence": float}
        """
        results = self.search(question)

        if not results:
            return {"answer": "", "triples": [], "confidence": 0.0}

        # 拼接 top 结果作为答案片段
        snippets = []
        triples = []
        for doc_id, score, chunk_content in results[:5]:
            snippets.append(chunk_content)
            triples.append({"doc_id": doc_id, "score": round(score, 4), "snippet": chunk_content[:120]})

        answer = "\n\n".join(snippets)
        confidence = min(results[0][1] / 2.0, 1.0) if results else 0.0

        return {"answer": answer, "triples": triples, "confidence": confidence}

    def search(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Tuple[str, float, str]]:
        """
        混合检索（BM25 + ChromaDB 向量 + RRF 融合）。

        Returns:
            [(doc_id, score, chunk_content), ...]
        """
        if top_k is None:
            top_k = self.rag.top_k

        # BM25 检索
        bm25_results = []
        if self._bm25_index:
            bm25_results = self.rag.bm25_search(query, self._bm25_index, limit=top_k * 2)

        # ChromaDB 向量检索
        vector_results = []
        try:
            query_embedding = self._generate_query_embedding(query)
            vector_results = self._vector_search(query_embedding, top_k=top_k * 2)
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")

        # RRF 融合
        if self.rag.hybrid_enabled and bm25_results and vector_results:
            fused = self.rag.rrf_fusion(vector_results, bm25_results, top_k)
        elif vector_results:
            fused = vector_results[:top_k]
        else:
            fused = bm25_results[:top_k]

        # 附加 chunk 内容（优先从 ChromaDB 获取，回退到内存缓存）
        chunk_map = {c["id"]: c["content"] for c in self._chunks}
        enriched = []
        for doc_id, score in fused:
            content = chunk_map.get(doc_id, "")
            if not content:
                # 尝试从 ChromaDB 获取
                try:
                    collection = self._get_chroma_collection()
                    result = collection.get(ids=[doc_id], include=["documents"])
                    if result and result["documents"]:
                        content = result["documents"][0]
                except Exception:
                    pass
            enriched.append((doc_id, score, content))

        return enriched

    def query_entity(self, name: str, entity_type: Optional[str] = None) -> Dict[str, Any]:
        """实体查询（退化为关键词搜索）"""
        return self.ask(name)

    def query_relation(
        self, entity: str, relation: str, target_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """关系查询（退化为组合关键词搜索）"""
        return self.ask(f"{entity} {relation}")

    # ------------------------------------------------------------------ #
    #                        摘要                                         #
    # ------------------------------------------------------------------ #

    def summary(self) -> str:
        lines = ["HybridKB Summary:"]
        lines.append(f"  Documents: {len(self._documents)}")
        lines.append(f"  Chunks: {len(self._chunks)}")
        lines.append(f"  BM25 index: {'built' if self._bm25_index else 'not built'}")
        try:
            collection = self._get_chroma_collection()
            lines.append(f"  Vector index: {collection.count()} vectors (ChromaDB)")
        except Exception:
            lines.append(f"  Vector index: not initialized")
        return "\n".join(lines)
