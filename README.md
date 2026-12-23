# LLM Wiki + RAG 混合系统

结合本体知识库（Ontology KB）和 RAG（Retrieval-Augmented Generation）的智能问答系统。

## 核心特性

- **本体驱动**：基于 `ontology.yaml` 定义实体类型、关系类型和属性约束
- **混合检索**：向量检索 + BM25 双路召回，RRF 融合排序
- **LLM 增强**：支持 OpenAI 兼容接口（火山引擎、Ollama 等），多 provider 链式降级
- **配置统一**：参考 flask_chat 的 .env 配置模式，所有参数集中在 `settings.yaml`

## 项目结构

```
llm_wiki_rag/
├── config/
│   ├── __init__.py          # Config 配置管理器
│   └── settings.yaml        # 配置文件（LLM、Embedding、RAG、KB 参数）
├── core/
│   ├── __init__.py
│   ├── hybrid_kb.py         # 混合知识库引擎
│   ├── rag_engine.py        # RAG 检索引擎（BM25 + 向量 + RRF）
│   └── llm_client.py        # LLM 调用客户端
├── services/
│   ├── __init__.py
│   └── wiki_service.py      # Wiki 服务层（整合 KB + RAG + LLM）
├── ontology_kb/             # 本体知识库引擎（自包含）
├── examples/
│   └── demo.py              # 示例脚本
├── data/
│   ├── documents/           # Wiki 文档目录
│   └── structured/          # 结构化数据目录
├── kb_store/                # 构建产物（图谱 + 向量索引）
├── ontology.yaml            # 本体定义文件
├── requirements.txt         # Python 依赖
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

参考 flask_chat 项目的 `.env` 文件，设置以下环境变量：

```bash
export OPENAI_API_KEY=your-api-key
export OPENAI_BASE_URL=https://api.openai.com/v1
export EMBEDDING_API_KEY=ollama
export EMBEDDING_BASE_URL=http://localhost:11434/v1
```

或直接编辑 `config/settings.yaml` 文件。

### 3. 构建知识库

```bash
python examples/demo.py build
```

### 4. 交互式问答

```bash
# 自然语言问答
python examples/demo.py ask "CRM系统由谁开发？"

# 实体查询
python examples/demo.py entity "研发部"

# 关系查询
python examples/demo.py relation "支付平台" depends_on
```

## 配置说明

`config/settings.yaml` 包含以下配置节：

- **llm**: LLM 模型配置（model、base_url、max_retries 等）
- **embedding**: Embedding 模型配置（model、dim 等）
- **rag**: RAG 检索参数（chunk_size、top_k、hybrid_enabled、bm25_weight 等）
- **kb**: 知识库配置（ontology_path、store_dir、wiki_dir 等）

详细配置项请参考 `config/settings.yaml` 文件注释。

## API 使用

```python
from llm_wiki_rag.services import WikiService

# 初始化服务
service = WikiService()
service.initialize()

# 自然语言问答
result = service.ask("CRM系统由谁开发？")
print(result["answer"])

# 实体查询
result = service.query_entity("研发部", "Department")

# 关系查询
result = service.query_relation("支付平台", "depends_on")
```

## 核心组件

- `ontology_kb.Ontology` - 本体加载与校验
- `ontology_kb.GraphStore` - 图谱存储
- `ontology_kb.VectorStore` - 向量索引
- `ontology_kb.QueryEngine` - 查询引擎
- RAG 混合检索（BM25 + 向量 + RRF 融合）
- LLM 调用客户端（支持多 provider 链式降级）
- 统一的配置管理（.env + settings.yaml）
- Wiki 服务层（整合 KB + RAG + LLM）

## 许可证

MIT License
