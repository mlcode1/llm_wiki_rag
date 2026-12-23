"""
LLM 调用客户端
==============
封装 OpenAI 兼容接口的调用逻辑，支持多 provider 链式降级。
参考 flask_chat 的 ai_service.py 实现。
"""

import os
import time
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM 调用客户端"""

    def __init__(self, config: Dict[str, Any]):
        """
        初始化 LLM 客户端。

        Args:
            config: LLM 配置字典
        """
        self.config = config
        self.api_key = config.get("api_key")
        self.base_url = config.get("base_url")
        self.model = config.get("model", "qwen3.7-max")
        self.max_retries = config.get("max_retries", 3)
        self.retry_delay = config.get("retry_delay_seconds", 2)
        self.fallback_model = config.get("fallback_model", "gpt-3.5-turbo")
        self.max_context_tokens = config.get("max_context_tokens", 4000)

        self._client = None

    @property
    def client(self):
        """获取 OpenAI 客户端（延迟初始化）"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key or "dummy",
                    base_url=self.base_url,
                )
            except ImportError:
                raise ImportError("openai package is required: pip install openai")
        return self._client

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        发送聊天请求。

        Args:
            messages: 消息列表 [{"role": "user", "content": "..."}]
            model: 模型名称（可选，默认使用配置中的模型）
            temperature: 温度参数
            max_tokens: 最大生成 token 数

        Returns:
            模型回复文本
        """
        if model is None:
            model = self.model

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(
                    f"LLM call failed (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    # 尝试降级到 fallback 模型
                    if model != self.fallback_model:
                        logger.info(f"Falling back to {self.fallback_model}")
                        return self.chat(
                            messages,
                            model=self.fallback_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    raise

        raise RuntimeError("LLM call failed after all retries")

    def ask_with_context(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        带上下文的问答。

        Args:
            question: 用户问题
            context: 检索到的上下文
            system_prompt: 系统提示词（可选）

        Returns:
            模型回复
        """
        if system_prompt is None:
            system_prompt = (
                "你是一个知识库助手。请根据提供的上下文信息回答用户问题。"
                "如果上下文中没有相关信息，请如实说明。"
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"上下文:\n{context}\n\n问题: {question}"},
        ]

        return self.chat(messages)

    def generate_embedding(self, text: str) -> List[float]:
        """
        生成文本嵌入向量。

        Args:
            text: 输入文本

        Returns:
            嵌入向量
        """
        try:
            response = self.client.embeddings.create(
                model=self.config.get("embedding_model", "text-embedding-3-small"),
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise
