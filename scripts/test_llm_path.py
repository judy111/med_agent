"""用本地假 OpenAI 兼容服务验证 DeepSeek / 内网模型调用路径。

不需要真实 API Key，也不会把任何数据发到外网。它会：
1. 启动一个只监听 127.0.0.1 的 /v1/chat/completions 假服务；
2. 用 OpenAI 兼容客户端跑完整的 EMR 图与指南 RAG 图；
3. 验证 Function Calling、校验 Agent 和引用回答链路。

运行：uv run python scripts/test_llm_path.py
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["LLM_PROVIDER"] = "local"
os.environ["LLM_BASE_URL"] = "http://127.0.0.1:8765/v1"
os.environ["LLM_MODEL"] = "fake-med-llm"
os.environ["LLM_API_KEY"] = "local-test-key"
os.environ["ALLOW_MOCK_FALLBACK"] = "false"

from med_agent.config import PACKAGE_DIR, get_settings

FIXTURE = json.loads(
    (PACKAGE_DIR / "data" / "samples" / "sample_extraction.json").read_text(encoding="utf-8")
)


def _tool_arguments(system_text: str) -> dict:
    if "改写" in system_text:
        return {}
    if "信息抽取" in system_text:
        return FIXTURE
    if "质控" in system_text or "校验" in system_text:
        return {"issues": []}
    if "指南" in system_text:
        return {
            "answer": "根据指南片段，一般高血压患者诊室血压目标<140/90 mmHg；如能耐受可进一步降至<130/80 mmHg [1]。",
            "used_citation_ids": [1],
            "insufficient_evidence": False,
        }
    return {}


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages", [])
        system_text = "\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "system"
        )
        arguments = _tool_arguments(system_text)
        tools = body.get("tools") or []
        response_format = body.get("response_format") or {}
        message: dict = {"role": "assistant", "content": None}

        if tools:
            tool_name = tools[0]["function"]["name"]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_fake_1",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        elif response_format.get("type") == "json_schema" or tools == [] and arguments:
            message = {
                "role": "assistant",
                "content": json.dumps(arguments, ensure_ascii=False),
            }
            finish_reason = "stop"
        else:
            message = {"role": "assistant", "content": "高血压 降压目标"}
            finish_reason = "stop"

        payload = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "fake-med-llm"),
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)

    get_settings.cache_clear()
    settings = get_settings()
    assert settings.active_provider == "local", settings.public_info()

    from med_agent.graph.emr_graph import run_emr_graph
    from med_agent.rag.graph import run_rag_query

    dialogue = settings.sample_dialogue_path.read_text(encoding="utf-8")
    emr = run_emr_graph(dialogue)
    assert emr["validation"].llm_checked is True
    assert emr["validation"].verdict == "pass", emr["validation"].issues
    trace_status = {item["node"]: item["status"] for item in emr["trace"]}
    assert trace_status.get("emr.extract") == "ok"
    assert trace_status.get("emr.validate_llm") == "ok"
    assert emr["branch"] == "pass"
    assert emr["finalized"] is True
    print("EMR path OK:", emr["validation"].counts(), emr["model_label"])

    rag = run_rag_query("一般高血压患者的降压目标是多少？", top_k=4)
    assert rag["citations"], rag
    assert rag["answer"].used_citation_ids == [1]
    print("RAG path OK:", rag["answer"].answer[:80], "citations:", len(rag["citations"]))

    server.shutdown()
    thread.join(timeout=2)
    print("All local OpenAI-compatible path checks passed.")


if __name__ == "__main__":
    main()
