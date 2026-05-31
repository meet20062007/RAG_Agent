from __future__ import annotations

import argparse
import json

from .graph import AgentPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A AI Agent Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    rag_parser = subparsers.add_parser("rag")
    rag_parser.add_argument("query")

    content_parser = subparsers.add_parser("content")
    content_parser.add_argument("summary")
    content_parser.add_argument("--type", default="executive report")

    email_parser = subparsers.add_parser("email")
    email_parser.add_argument("content")
    email_parser.add_argument("--recipient", required=True)

    pipeline_parser = subparsers.add_parser("pipeline")
    pipeline_parser.add_argument("query")
    pipeline_parser.add_argument("--recipient", required=True)
    pipeline_parser.add_argument("--type", default="executive report")

    args = parser.parse_args()
    agent_pipeline = AgentPipeline()

    if args.command == "rag":
        result = agent_pipeline.run_rag(args.query)
    elif args.command == "content":
        result = agent_pipeline.run_content(args.summary, args.type)
    elif args.command == "email":
        result = agent_pipeline.run_email(args.content, args.recipient)
    else:
        result = agent_pipeline.run_pipeline(args.query, args.recipient, args.type)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
