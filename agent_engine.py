"""
Agent Engine — 基于 RAGEngine 工具化的 Agent 循环
支持：search_knowledge_base / list_documents / get_document_summary
"""
import json
from llm_client import get_llm
from rag_engine import RAGEngine, NUM_CTX

# ── 工具定义 ──────────────────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "从知识库检索与问题相关的文档片段。"
                "当需要查找专业知识、技术规程、规范、标准等信息时调用。"
                "可多次调用以检索不同角度的内容。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索查询语句，应具体、明确",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认 6，最大 12",
                        "default": 6,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": (
                "列出知识库中已有的所有文档名称和摘要。"
                "用于了解知识库内容范围，或在不确定去哪里查找时先浏览文档列表。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document_summary",
            "description": (
                "获取指定文档的详细摘要。"
                "doc_id 从 list_documents 的返回结果中获取。"
                "适合在需要了解某份文档整体内容时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "文档的唯一标识符",
                    },
                },
                "required": ["doc_id"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "你是公众电气股份有限公司的知识库智能助手，可以使用以下工具：\n"
    "- search_knowledge_base：从知识库检索相关文档片段\n"
    "- list_documents：查看知识库中所有文档的列表和摘要\n"
    "- get_document_summary：获取某份文档的详细摘要\n\n"
    "工作原则：\n"
    "1. 对于专业性问题，优先调用工具检索知识库再作答\n"
    "2. 若一次检索信息不足，可换不同关键词再次检索\n"
    "3. 综合多个来源回答时，在句末标注【来源：文件名】\n"
    "4. 知识库中确实没有相关内容时，明确说明，不要捏造\n"
    "5. 始终用中文回答，语言简洁、专业、有条理"
)

MAX_ITERATIONS = 6  # 最大工具调用轮次，防止无限循环


class AgentEngine:
    def __init__(self, rag: RAGEngine):
        self.rag = rag

    # ── 工具执行 ─────────────────────────────────────────────────────────────

    def _execute_tool(self, name: str, args: dict) -> str:
        if name == "search_knowledge_base":
            query = args.get("query", "").strip()
            top_k = min(int(args.get("top_k", 6)), 12)
            if not query:
                return "查询语句为空，请提供有效的检索词"
            results = self.rag.search(query, top_k, skip_rewrite=False)
            if not results:
                return "知识库中未找到与该查询相关的内容"
            parts = []
            for i, r in enumerate(results, 1):
                content = r.get("context_content") or r.get("content", "")
                parts.append(f"【来源{i} | {r['filename']}】\n{content}")
            return "\n\n".join(parts)

        elif name == "list_documents":
            docs = self.rag.list_documents()
            if not docs:
                return "知识库为空，尚未上传任何文档"
            lines = []
            for d in docs:
                summary_preview = (d.get("summary") or "")[:80]
                if summary_preview:
                    summary_preview = f"  摘要：{summary_preview}…"
                lines.append(
                    f"- 文件名：{d['filename']}\n"
                    f"  doc_id：{d['doc_id']}  |  块数：{d['chunks']}"
                    + (f"\n{summary_preview}" if summary_preview else "")
                )
            return "当前知识库文档列表：\n\n" + "\n\n".join(lines)

        elif name == "get_document_summary":
            doc_id = args.get("doc_id", "").strip()
            docs = {d["doc_id"]: d for d in self.rag.list_documents()}
            doc = docs.get(doc_id)
            if not doc:
                return f"未找到 doc_id={doc_id} 的文档，请先用 list_documents 确认正确的 doc_id"
            summary = doc.get("summary") or "该文档摘要尚未生成，请稍后再试"
            return f"文档《{doc['filename']}》摘要：\n\n{summary}"

        return f"未知工具：{name}"

    # ── Agent 主循环（生成器，yield 事件字典）────────────────────────────────

    def stream_agent(self, query: str, history: list = None):
        """
        yield 事件格式：
          {"type": "thinking",    "tool": str, "args": dict}   # 正在调用工具
          {"type": "tool_result", "tool": str, "content": str} # 工具返回摘要
          {"type": "sources",     "sources": list}              # 检索来源（仅 search_knowledge_base）
          {"type": "token",       "content": str}              # 流式输出 token
          {"type": "done"}                                     # 结束
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for turn in history[-6:]:
                messages.append({
                    "role": turn["role"],
                    "content": turn["content"][:1500],
                })
        messages.append({"role": "user", "content": query})

        for _iteration in range(MAX_ITERATIONS):
            # 非流式请求：判断是否需要调用工具
            try:
                msg = get_llm().chat(
                    messages, tools=TOOLS,
                    options={"num_ctx": NUM_CTX, "temperature": 0.2}, timeout=90,
                )
            except Exception as e:
                yield {"type": "token", "content": f"[Agent 请求失败：{e}]"}
                yield {"type": "done"}
                return

            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                # 无工具调用 → 流式输出最终回答
                # 将上一轮（可能为空）的 assistant 消息移除，改为流式生成
                messages.append({"role": "assistant", "content": msg.get("content", "")})
                try:
                    for token in get_llm().stream(
                        messages[:-1],
                        options={"num_ctx": NUM_CTX, "temperature": 0.4, "top_p": 0.9},
                        timeout=180,
                    ):
                        yield {"type": "token", "content": token}
                except Exception as e:
                    yield {"type": "token", "content": f"[流式输出失败：{e}]"}

                yield {"type": "done"}
                return

            # 有工具调用 → 执行工具并将结果追加到消息链
            messages.append({
                "role":       "assistant",
                "content":    msg.get("content", ""),
                "tool_calls": tool_calls,
            })

            for tc in tool_calls:
                func      = tc.get("function", {})
                tool_name = func.get("name", "")
                tool_args = func.get("arguments", {})
                if isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:
                        tool_args = {}

                yield {"type": "thinking", "tool": tool_name, "args": tool_args}

                result = self._execute_tool(tool_name, tool_args)

                # 如果是 search_knowledge_base，额外发送完整的 sources 数据
                if tool_name == "search_knowledge_base":
                    query_str = tool_args.get("query", "").strip()
                    top_k_val = min(int(tool_args.get("top_k", 6)), 12)
                    if query_str:
                        search_results = self.rag.search(query_str, top_k_val, skip_rewrite=False)
                        if search_results:
                            yield {"type": "sources", "sources": search_results}

                # 向前端发送结果摘要（前 200 字，避免 SSE 包过大）
                preview = result[:200] + ("…" if len(result) > 200 else "")
                yield {"type": "tool_result", "tool": tool_name, "content": preview}

                tool_message = {"role": "tool", "content": result, "name": tool_name}
                if tc.get("id"):
                    tool_message["tool_call_id"] = tc["id"]
                messages.append(tool_message)

        # 超出最大迭代次数，强制输出
        yield {"type": "token", "content": "（已达到最大推理步数，请尝试缩小问题范围后重新提问）"}
        yield {"type": "done"}
