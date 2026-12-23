"""
配置管理
========
从 settings.yaml 加载配置，支持环境变量覆盖。
参考 flask_chat 的 .env 配置模式。
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError:
    raise ImportError("PyYAML is required: pip install pyyaml")

# 加载 .env 文件（如果存在）
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent.parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
except ImportError:
    pass  # python-dotenv 可选


class Config:
    """配置管理器"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器。

        Args:
            config_path: 配置文件路径，默认使用项目根目录的 settings.yaml
        """
        if config_path is None:
            # 默认查找路径
            candidates = [
                Path(__file__).parent.parent / "config" / "settings.yaml",
                Path("llm_wiki_rag/config/settings.yaml"),
                Path("config/settings.yaml"),
            ]
            for candidate in candidates:
                if candidate.exists():
                    config_path = str(candidate)
                    break
            else:
                raise FileNotFoundError(
                    "Cannot find settings.yaml. Please specify config_path."
                )

        self.config_path = config_path
        self._config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """加载 YAML 配置文件"""
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值，支持点号分隔的嵌套键。

        Args:
            key: 配置键，如 "llm.model" 或 "rag.top_k"
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def get_env(self, env_key: str, default: Optional[str] = None) -> Optional[str]:
        """
        获取环境变量值。

        Args:
            env_key: 环境变量名
            default: 默认值

        Returns:
            环境变量值
        """
        return os.environ.get(env_key, default)

    def get_with_env_fallback(
        self, config_key: str, env_key: Optional[str] = None, default: Any = None
    ) -> Any:
        """
        获取配置值，优先使用环境变量覆盖。

        Args:
            config_key: 配置键
            env_key: 环境变量名（可选）
            default: 默认值

        Returns:
            配置值
        """
        # 先尝试环境变量
        if env_key:
            env_value = self.get_env(env_key)
            if env_value is not None:
                return env_value

        # 再尝试配置文件
        config_value = self.get(config_key)
        if config_value is not None:
            return config_value

        # 最后检查配置中的 env_key
        env_key_from_config = self.get(f"{config_key}_env")
        if env_key_from_config:
            env_value = self.get_env(env_key_from_config)
            if env_value is not None:
                return env_value

        return default

    @property
    def llm_config(self) -> Dict[str, Any]:
        """LLM 配置"""
        return {
            "api_key": self.get_with_env_fallback("llm.api_key", "OPENAI_API_KEY"),
            "base_url": self.get_with_env_fallback("llm.base_url", "OPENAI_BASE_URL"),
            "model": self.get_with_env_fallback("llm.model", default="qwen3.7-max"),
            "available_models": self.get("llm.available_models", ""),
            "max_context_tokens": self.get("llm.max_context_tokens", 4000),
            "max_retries": self.get("llm.max_retries", 3),
            "retry_delay_seconds": self.get("llm.retry_delay_seconds", 2),
            "fallback_model": self.get("llm.fallback_model", "gpt-3.5-turbo"),
        }

    @property
    def embedding_config(self) -> Dict[str, Any]:
        """Embedding 配置"""
        return {
            "api_key": self.get_with_env_fallback(
                "embedding.api_key", "EMBEDDING_API_KEY"
            ),
            "base_url": self.get_with_env_fallback(
                "embedding.base_url", "EMBEDDING_BASE_URL"
            ),
            "model": self.get_with_env_fallback(
                "embedding.model", default="qwen3-embedding:8b"
            ),
            "dim": self.get("embedding.dim", 4096),
        }

    @property
    def rag_config(self) -> Dict[str, Any]:
        """RAG 配置"""
        return {
            "chunk_size": self.get("rag.chunk_size", 500),
            "chunk_overlap": self.get("rag.chunk_overlap", 50),
            "top_k": self.get("rag.top_k", 5),
            "hybrid_enabled": self.get("rag.hybrid_enabled", True),
            "bm25_weight": self.get("rag.bm25_weight", 0.3),
            "vector_weight": self.get("rag.vector_weight", 0.7),
            "rrf_k": self.get("rag.rrf_k", 60),
            "bm25_max_chunks": self.get("rag.bm25_max_chunks", 20000),
            "query_rewrite_enabled": self.get("rag.query_rewrite_enabled", False),
            "rerank_enabled": self.get("rag.rerank_enabled", False),
        }

    @property
    def kb_config(self) -> Dict[str, Any]:
        """知识库配置"""
        return {
            "store_dir": self.get("kb.store_dir", "kb_store"),
            "wiki_dir": self.get("kb.wiki_dir", "data/documents"),
            "structured_dir": self.get("kb.structured_dir", "data/structured"),
        }

    def summary(self) -> str:
        """返回配置摘要"""
        lines = ["Configuration Summary:"]
        lines.append(f"  Config file: {self.config_path}")
        lines.append(f"  LLM model: {self.llm_config['model']}")
        lines.append(f"  Embedding model: {self.embedding_config['model']}")
        lines.append(f"  RAG top_k: {self.rag_config['top_k']}")
        lines.append(f"  KB ontology: {self.kb_config['ontology_path']}")
        return "\n".join(lines)
