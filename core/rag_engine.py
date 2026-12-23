"""
RAG 检索引擎
============
实现混合检索（向量 + BM25 双路召回，RRF 融合）。
参考 flask_chat 的 rag_service.py 实现。
"""

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any


class RAGEngine:
    """RAG 检索引擎"""

    def __init__(self, config: Dict[str, Any]):
        """
        初始化 RAG 引擎。

        Args:
            config: RAG 配置字典
        """
        self.config = config
        self.chunk_size = config.get("chunk_size", 500)
        self.chunk_overlap = config.get("chunk_overlap", 50)
        self.top_k = config.get("top_k", 5)
        self.hybrid_enabled = config.get("hybrid_enabled", True)
        self.bm25_weight = config.get("bm25_weight", 0.3)
        self.vector_weight = config.get("vector_weight", 0.7)
        self.rrf_k = config.get("rrf_k", 60)

        # BM25 参数
        self._BM25_K1 = 1.5
        self._BM25_B = 0.75

    def chunk_text(self, text: str) -> List[str]:
        """
        文本分块。

        Args:
            text: 输入文本

        Returns:
            分块列表
        """
        text = text.strip()
        if not text:
            return []

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:])
                break
            chunk = text[start:end]
            last_sep = -1
            for sep in ["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";", " ", ""]:
                idx = chunk.rfind(sep)
                if idx > self.chunk_size // 3:
                    last_sep = idx + len(sep)
                    break
            if last_sep > 0:
                chunk = chunk[:last_sep]
                end = start + last_sep
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap if end > self.chunk_overlap else end

        return [c for c in chunks if c]

    def _tokenize(self, text: str) -> List[str]:
        """简单的中英文分词"""
        if not text:
            return []
        tokens = re.findall(r'[\u4e00-\u9fff]|[a-zA-Z0-9]+', text.lower())
        return tokens

    def build_bm25_index(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        构建 BM25 倒排索引。

        Args:
            documents: 文档列表，每个文档包含 'id' 和 'content' 字段

        Returns:
            BM25 索引字典
        """
        n = len(documents)
        if n == 0:
            return None

        postings = defaultdict(list)
        doc_lens = [0] * n
        total_len = 0

        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            tf_map = defaultdict(int)
            for tok in self._tokenize(content):
                tf_map[tok] += 1
            doc_len = sum(tf_map.values())
            doc_lens[i] = doc_len
            total_len += doc_len
            for tok, tf in tf_map.items():
                postings[tok].append((i, tf))

        return {
            "k1": self._BM25_K1,
            "b": self._BM25_B,
            "n": n,
            "avg_dl": total_len / n if n > 0 else 0,
            "postings": dict(postings),
            "doc_lens": doc_lens,
            "documents": documents,
        }

    def bm25_search(
        self, query: str, index: Dict[str, Any], limit: int = 10
    ) -> List[Tuple[str, float]]:
        """
        BM25 词法检索。

        Args:
            query: 查询文本
            index: BM25 索引
            limit: 返回结果数量上限

        Returns:
            [(doc_id, score), ...] 按分数降序
        """
        if not index:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        k1, b, n, avg_dl = index["k1"], index["b"], index["n"], index["avg_dl"]
        doc_lens = index["doc_lens"]
        postings = index["postings"]

        scores = defaultdict(float)
        for tok in set(query_tokens):
            plist = postings.get(tok)
            if not plist:
                continue
            df = len(plist)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            for row_idx, tf in plist:
                denom = tf + k1 * (1 - b + b * doc_lens[row_idx] / max(avg_dl, 1.0))
                scores[row_idx] += idf * (tf * (k1 + 1)) / denom

        if not scores:
            return []

        documents = index["documents"]
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        return [(documents[i]["id"], score) for i, score in ranked]

    def rrf_fusion(
        self,
        vector_results: List[Tuple[str, float]],
        bm25_results: List[Tuple[str, float]],
        top_k: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """
        RRF (Reciprocal Rank Fusion) 融合两路检索结果。

        Args:
            vector_results: 向量检索结果 [(doc_id, score), ...]
            bm25_results: BM25 检索结果 [(doc_id, score), ...]
            top_k: 返回结果数量上限

        Returns:
            融合后的结果 [(doc_id, rrf_score), ...]
        """
        if top_k is None:
            top_k = self.top_k

        k = self.rrf_k
        rrf_scores = defaultdict(float)

        # 向量结果贡献
        for rank, (doc_id, _) in enumerate(vector_results):
            rrf_scores[doc_id] += self.vector_weight / (k + rank + 1)

        # BM25 结果贡献
        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] += self.bm25_weight / (k + rank + 1)

        # 按 RRF 分数排序
        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])
        return ranked[:top_k]

    def hybrid_search(
        self,
        query: str,
        vector_store: Any,
        bm25_index: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """
        混合检索（向量 + BM25）。

        Args:
            query: 查询文本
            vector_store: 向量存储对象（需有 search 方法）
            bm25_index: BM25 索引（可选）
            top_k: 返回结果数量上限

        Returns:
            融合后的结果 [(doc_id, score), ...]
        """
        if top_k is None:
            top_k = self.top_k

        # 向量检索
        vector_results = []
        if hasattr(vector_store, "search"):
            try:
                vector_results = vector_store.search(query, top_k=top_k * 2)
            except Exception:
                pass

        # BM25 检索
        bm25_results = []
        if bm25_index and self.hybrid_enabled:
            bm25_results = self.bm25_search(query, bm25_index, limit=top_k * 2)

        # 融合
        if self.hybrid_enabled and bm25_results:
            return self.rrf_fusion(vector_results, bm25_results, top_k)
        else:
            return vector_results[:top_k]
