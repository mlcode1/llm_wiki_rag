#!/usr/bin/env python3
"""
LLM Wiki + RAG 混合系统示例
===========================
演示如何使用混合知识库进行智能问答。

用法:
  # 构建知识库
  python examples/demo.py build

  # 交互式问答
  python examples/demo.py ask "CRM系统由谁开发？"

  # 实体查询
  python examples/demo.py entity "研发部"

  # 关系查询
  python examples/demo.py relation "支付平台" depends_on
"""

import argparse
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
parent_dir = os.path.dirname(project_root)
sys.path.insert(0, parent_dir)       # 使 from llm_wiki_rag.xxx 可用
os.chdir(project_root)               # 确保工作目录为项目根

from llm_wiki_rag.services import WikiService


def main():
    parser = argparse.ArgumentParser(description="LLM Wiki + RAG Demo")
    parser.add_argument("command", choices=["build", "ask", "entity", "relation"],
                        help="命令类型")
    parser.add_argument("args", nargs="*", help="命令参数")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--no-llm", action="store_true", help="不使用 LLM 增强")
    args = parser.parse_args()

    # 初始化服务
    service = WikiService(args.config)

    if args.command == "build":
        print("=" * 60)
        print("Building Knowledge Base...")
        print("=" * 60)
        service.initialize(load_existing=False)
        print("\nBuild complete!")

    elif args.command == "ask":
        if not args.args:
            print("Error: Please provide a question")
            return
        question = " ".join(args.args)
        print(f"\nQuestion: {question}")
        print("-" * 60)
        result = service.ask(question, use_llm=not args.no_llm)
        print(f"Answer: {result.get('answer', 'N/A')}")
        print(f"Confidence: {result.get('confidence', 0):.1%}")
        if result.get('kb_triples'):
            print(f"KB Triples: {len(result['kb_triples'])} found")

    elif args.command == "entity":
        if not args.args:
            print("Error: Please provide an entity name")
            return
        entity_name = args.args[0]
        entity_type = args.args[1] if len(args.args) > 1 else None
        print(f"\nQuerying entity: {entity_name} (type={entity_type})")
        print("-" * 60)
        result = service.query_entity(entity_name, entity_type)
        print(f"Found {len(result.get('triples', []))} triples")
        for triple in result.get('triples', [])[:5]:
            print(f"  {triple}")

    elif args.command == "relation":
        if len(args.args) < 2:
            print("Error: Please provide entity and relation type")
            return
        entity = args.args[0]
        relation = args.args[1]
        target_type = args.args[2] if len(args.args) > 2 else None
        print(f"\nQuerying relation: {entity} --{relation}--> ?")
        print("-" * 60)
        result = service.query_relation(entity, relation, target_type)
        print(f"Found {len(result.get('triples', []))} triples")
        for triple in result.get('triples', [])[:5]:
            print(f"  {triple}")


if __name__ == "__main__":
    main()
