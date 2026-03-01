# Project 3: Agentic Workflow with Tool Use

Design and build a general-purpose AI agent that performs multi-step reasoning, dynamically selects and calls tools, produces structured outputs, and supports human-in-the-loop clarification — with full observability, persistent memory, and a head-to-head comparison across three LLM backends (Claude Sonnet 4, GPT-4o, and Llama 3).

---

## Design Decisions (Resolved)

All clarifying questions have been answered. These are the locked-in decisions driving the implementation:

### Agent Identity & Scope

| # | Question | Decision | Implications |
|---|---|---|---|
| 1 | **Agent type** | Hybrid: research-first with structured outputs | Agent explores open-endedly (web search, document analysis) but produces structured deliverables (summaries with citations, data tables, generated reports). Graph has both iterative research loops and structured synthesis nodes. |
| 2 | **Domain** | General-purpose | No domain restriction. Agent can research any topic. Tools are generic (web search, code, files). System prompt is domain-agnostic. Evaluation uses diverse benchmark queries. |
| 3 | **Max reasoning steps** | Capped at 5 steps | Tight budget forces efficient tool use. Simple queries = 1-2 steps, complex = 4-5. If the agent can't answer in 5 steps, it synthesizes a partial answer with what it has. |
| 4 | **Clarifying questions** | Yes, human-in-the-loop | Agent can ask the user for clarification instead of guessing. Adds a "clarify" transition in the state graph. Counts as a step toward the 5-step cap. |

### Tool Design

| # | Question | Decision | Implications |
|---|---|---|---|
| 5 | **Tool set** | 3 core + 1 write tool: Web Search, Code Interpreter, File Reader, Notification/Export | Web search for research. Code interpreter for computation + data analysis + file generation (CSVs, charts). File reader for document ingestion. Notification tool for exporting/emailing results. |
| 6 | **Side effects** | Code interpreter writes files; notification tool sends results | Code interpreter can save CSVs, charts, reports to a sandboxed output directory. Notification tool sends results via webhook/email. Both require **user confirmation** before executing write operations. |
| 7 | **Tool nesting** | Agent is sole orchestrator | No tool-to-tool calls. Only the agent decides what to call and when. Clean trace, easy debugging. |
| 8 | **Failure handling** | Retry once, then adapt plan | On tool failure: retry once with exponential backoff. If still fails, the agent receives the error and must re-plan (try a different tool or approach). No cascading retries. |

### State & Memory

| # | Question | Decision | Implications |
|---|---|---|---|
| 9 | **Turn mode** | Multi-turn with reset option | Conversational by default. User can ask follow-ups that build on previous context. "New session" button resets all state. |
| 10 | **State persistence between steps** | Full state with working memory | Persist: raw tool results (scratchpad), structured extracted data (entities, facts, numbers), AND a condensed working memory summary the agent updates each step. Working memory prevents context overflow on long chains. |
| 11 | **Session persistence** | Across sessions (Redis) | Conversations stored in Redis with TTL. User can return to a session by ID. Sessions expire after 24 hours of inactivity. |

### Evaluation

| # | Question | Decision | Implications |
|---|---|---|---|
| 12 | **Success definition** | All three: task completion + tool efficiency + output quality | Evaluate: did it answer correctly? Did it use minimal tools? Was the output well-structured, cited, and clear? Three-dimensional scoring. |
| 13 | **Benchmark dataset** | Existing agent benchmarks (GAIA, AgentBench, ToolBench) | Use standardized benchmarks for credibility. Adapt tool schemas to match benchmark expectations. Supplement with 10-15 custom queries that showcase our specific tool set. |

### Infrastructure

| # | Question | Decision | Implications |
|---|---|---|---|
| 14 | **LLM backend** | All three: Claude Sonnet 4, GPT-4o, AND Llama 3 (open-source) | Run the same agent graph with all three LLMs. Compare: tool-calling accuracy, output quality, latency, cost. Configurable via `LLM_PROVIDER` env var. Use Anthropic SDK, OpenAI SDK, and vLLM/Ollama respectively. |
| 15 | **Cost budget** | < $0.50 per query | With 5-step cap: ~5 LLM calls + 3-5 tool calls. Claude/GPT-4o stays well under $0.50. Llama 3 is free (local inference). Track actual cost per query per LLM. |
| 16 | **Deployment** | Local dev with Docker Compose | Docker Compose orchestrates: agent API, Redis (session persistence), Streamlit UI, and optionally Ollama (for Llama 3 local inference). |

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                            │
│              Streamlit Chat UI  /  REST API / WebSocket            │
│                                                                    │
│  - Chat input with streaming agent thoughts                        │
│  - Confirmation modals for write operations                        │
│  - Trace viewer (expandable reasoning chain)                       │
│  - Session selector (continue or new session)                      │
└──────────────────────┬────────────────────────────────────────────┘
                       │
┌──────────────────────▼────────────────────────────────────────────┐
│                   AGENT ORCHESTRATOR (LangGraph)                   │
│                                                                    │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌────────────┐  │
│  │  PLAN    │───►│ EXECUTE  │───►│ REFLECT  │───►│ SYNTHESIZE │  │
│  │  (Think) │    │ (Act)    │    │ (Observe)│    │ (Answer)   │  │
│  └──────────┘    └────┬─────┘    └──────────┘    └────────────┘  │
│       ▲    │          │              │                  │         │
│       │    │          │              │                  │         │
│       │    ▼          │              │                  │         │
│  ┌──────────┐         │              │                  │         │
│  │ CLARIFY  │         │              │                  │         │
│  │ (Ask User)│        │              │                  │         │
│  └──────────┘         │              │                  │         │
│       ▲               │              │                  │         │
│       └───────────────┘──────────────┘──────────────────┘         │
│                       │                                           │
│            ┌──────────▼───────────┐                               │
│            │   STATE MANAGER      │                               │
│            │  - Messages          │                               │
│            │  - Scratchpad        │                               │
│            │  - Working memory    │                               │
│            │  - Structured data   │                               │
│            │  - Step counter (≤5) │                               │
│            └──────────────────────┘                               │
│                                                                    │
│  LLM Backend (configurable):                                       │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────────────┐       │
│  │ Claude S4    │ │ GPT-4o       │ │ Llama 3 (Ollama)     │       │
│  │ (Anthropic)  │ │ (OpenAI)     │ │ (local inference)    │       │
│  └──────────────┘ └──────────────┘ └──────────────────────┘       │
└──────────────────────┬────────────────────────────────────────────┘
                       │
┌──────────────────────▼────────────────────────────────────────────┐
│                      TOOL REGISTRY                                 │
│                                                                    │
│  ┌────────────────┐ ┌────────────────────┐ ┌────────────────────┐ │
│  │ Web Search     │ │ Code Interpreter   │ │ File Reader        │ │
│  │ (Tavily API)   │ │ (Sandboxed Python) │ │ (PDF/CSV/JSON/TXT) │ │
│  │                │ │                    │ │                    │ │
│  │ Read-only      │ │ Read + Write       │ │ Read-only          │ │
│  │ No confirm     │ │ ⚠ Confirm writes  │ │ No confirm         │ │
│  └────────────────┘ └────────────────────┘ └────────────────────┘ │
│  ┌──────────────────────┐                                         │
│  │ Notification/Export  │                                         │
│  │ (Webhook/Email)      │                                         │
│  │ ⚠ Always confirm    │                                         │
│  └──────────────────────┘                                         │
└──────────────────────┬────────────────────────────────────────────┘
                       │
┌──────────────────────▼────────────────────────────────────────────┐
│                  PERSISTENCE & OBSERVABILITY                       │
│                                                                    │
│  Redis                          Structured Trace Logs              │
│  - Session state                - Every LLM call (prompt, resp,    │
│  - Conversation history           tokens, latency, model)         │
│  - Working memory snapshots     - Every tool call (name, args,     │
│  - 24hr TTL                       result, latency, success)       │
│                                 - Decision graph (Mermaid/Graphviz)│
│                                 - Cost tracking per query per LLM  │
└───────────────────────────────────────────────────────────────────┘
```

---

## Implementation Plan

### Phase 1: Tool Implementation (Week 1)

**Goal:** Build reliable, well-tested tools with a unified interface and confirmation gates for write operations.

Each tool follows a standard interface:

```python
@dataclass
class ToolResult:
    success: bool
    data: Any              # Structured output
    error: str | None      # Error message if failed
    latency_ms: float
    requires_confirmation: bool = False  # True for write operations

class Tool(ABC):
    name: str
    description: str       # What the LLM reads to decide when to use this tool
    parameters: dict       # JSON Schema for input validation
    read_only: bool        # If False, requires user confirmation before executing

    def run(self, input: dict) -> ToolResult
```

1. **Web Search Tool (Tavily API)**
   - Input: `{query: str, max_results: int (default 5), search_depth: "basic" | "advanced"}`
   - Output: `{results: [{title, url, snippet, content, score}], query, response_time}`
   - `search_depth="basic"` for speed (snippets only), `"advanced"` for full page content
   - Error handling: rate limits → retry once with 2s backoff; empty results → return `{results: [], message: "No results found"}`
   - Read-only: yes (no confirmation needed)
   - Latency budget: < 3 seconds

2. **Code Interpreter (Sandboxed Python)**
   - Input: `{code: str, description: str}`
   - Output: `{stdout: str, stderr: str, return_value: Any, files_created: [str]}`
   - Execution environment:
     - Sandboxed subprocess with `RestrictedPython` or Docker-based isolation
     - Whitelisted modules: `math`, `statistics`, `datetime`, `json`, `csv`, `pandas`, `matplotlib`, `numpy`
     - Blocked: `os`, `sys`, `subprocess`, `shutil`, `socket`, `requests` (agent uses web search for internet access)
     - Resource limits: 10-second timeout, 256MB memory cap
   - File writes: code can save to a sandboxed `/output/` directory (CSVs, PNGs, text files)
   - **Write operations require user confirmation** — agent proposes the code, user approves before execution
   - Read-only: **no** (can write files)

3. **File Reader**
   - Input: `{file_path: str, max_tokens: int (default 4000)}`
   - Output: `{content: str, metadata: {format, pages, word_count, char_count}, truncated: bool}`
   - Supported formats: PDF (via `PyMuPDF`), CSV (first 100 rows + schema), JSON (pretty-print, truncated), plain text, Markdown
   - Size limits: truncate to `max_tokens` to prevent context overflow
   - Read-only: yes (no confirmation needed)
   - Latency budget: < 2 seconds

4. **Notification/Export Tool**
   - Input: `{method: "webhook" | "email", destination: str, subject: str, body: str, attachments: [str]}`
   - Output: `{sent: bool, method, destination, timestamp}`
   - Webhook: POST to a configurable URL with JSON payload
   - Email: send via SMTP (configurable in env vars) or a service like SendGrid
   - **Always requires user confirmation** — agent proposes the notification, user reviews content and approves
   - Read-only: **no**
   - Latency budget: < 5 seconds

5. **Tool Registry**
   - Central registry: `dict[str, Tool]`
   - Auto-generates tool descriptions in the format required by each LLM:
     - Claude: `tools` parameter format (Anthropic SDK)
     - GPT-4o: `functions` / `tools` parameter format (OpenAI SDK)
     - Llama 3: tool-use prompt template format
   - Pre-execution validation: validate input against JSON Schema before calling the tool
   - Post-execution logging: log every call with input, output, latency, success/failure
   - Confirmation gate: if `tool.read_only == False`, pause and request user confirmation before executing

**Deliverable:** 4 tools with unit tests, tool registry with schema generation for all 3 LLM formats, confirmation gate system.

---

### Phase 2: Agent Core — State Graph (Week 1-2)

**Goal:** Build the agent's reasoning loop using LangGraph with a 5-step cap and human-in-the-loop clarification.

1. **Define the agent state schema**
   ```python
   @dataclass
   class AgentState:
       messages: list[Message]              # Full conversation history
       scratchpad: list[ToolResult]         # Raw tool outputs from current chain
       working_memory: str                  # Condensed summary of key facts found so far
       structured_data: dict                # Extracted entities, numbers, facts (key-value)
       current_plan: str                    # Agent's current thinking/plan
       step_count: int                      # Current step (0-5)
       max_steps: int = 5                   # Hard cap
       total_tokens: int = 0               # Running token count for cost tracking
       total_cost: float = 0.0             # Running cost in dollars
       final_answer: str | None = None     # Set when agent is done
       status: Literal["planning", "executing", "reflecting",
                        "clarifying", "synthesizing", "done", "error"]
       llm_provider: str                    # "claude" | "gpt4o" | "llama3"
       confirmation_pending: dict | None    # Write operation awaiting user approval
   ```

2. **Build the reasoning graph nodes**

   - **Planner Node:** Takes current state → decides next action
     - Input: messages + working memory + scratchpad summary + step count
     - Output: one of:
       - `{"action": "tool_call", "tool": "web_search", "args": {...}}`
       - `{"action": "synthesize"}` — enough info, produce final answer
       - `{"action": "clarify", "question": "..."}` — ask user for clarification
     - Uses the configured LLM with tool-use / function-calling API
     - If `step_count >= max_steps - 1`, force synthesis (save last step for answer)

   - **Executor Node:** Calls the selected tool
     - Validate input against tool's JSON Schema
     - Check if tool requires confirmation → if yes, set `confirmation_pending` and pause
     - Execute with timeout (per-tool limit)
     - On success: add result to scratchpad, increment step count
     - On failure: retry once → if still fails, add error to scratchpad, let Reflector handle it

   - **Reflector Node:** Reviews the latest tool output
     - Is the result relevant and useful?
     - Update working memory: condense new findings into the running summary
     - Update structured data: extract entities, numbers, facts into key-value store
     - Decide: more steps needed (→ Planner) or enough info (→ Synthesizer)?
     - If step_count >= max_steps → force Synthesizer

   - **Clarify Node:** Sends a clarifying question to the user
     - Pauses the agent execution
     - Returns the question to the UI
     - On user response: add to messages, resume at Planner
     - Counts as one step

   - **Synthesizer Node:** Produces the final answer
     - Input: working memory + scratchpad + structured data + original query
     - Generate a well-structured answer with:
       - Citations (URLs from web search)
       - Data tables (from code interpreter)
       - File references (from file reader)
     - Format: Markdown with headers, bullets, code blocks as appropriate

3. **Define the graph edges (transitions)**
   ```
   START → Planner
   Planner → Executor        (if tool call decided)
   Planner → Synthesizer     (if enough info gathered)
   Planner → Clarify         (if clarification needed)
   Executor → Reflector      (after tool completes)
   Executor → WAIT           (if confirmation pending — resume after user approves/rejects)
   Reflector → Planner       (if more steps needed AND step_count < max_steps)
   Reflector → Synthesizer   (if enough info OR step_count >= max_steps)
   Clarify → WAIT            (pause for user input)
   Clarify (user responds) → Planner
   Synthesizer → END
   ```

4. **LLM abstraction layer**
   - Unified interface for all three LLM backends:
     ```python
     class LLMBackend(ABC):
         def chat(messages, tools) -> LLMResponse
         def get_cost(input_tokens, output_tokens) -> float
     ```
   - Implementations:
     - `ClaudeBackend` — Anthropic SDK, `claude-sonnet-4-20250514`
     - `GPT4oBackend` — OpenAI SDK, `gpt-4o`
     - `Llama3Backend` — Ollama API (local), `llama3:8b-instruct`
   - Tool schema conversion: each backend converts the universal tool definitions into its native format
   - Selectable via `LLM_PROVIDER` env var

5. **Safety controls**
   - Hard 5-step cap (non-negotiable)
   - Token budget: if `total_tokens > 50,000` in a single chain, force synthesis
   - Tool deduplication: if the same tool is called with identical args twice → skip, use cached result
   - Cycle detection: if the Planner proposes the same plan 2x in a row → force synthesis
   - Confirmation timeout: write operations pending > 5 minutes → auto-cancel

**Deliverable:** Working LangGraph agent with 5 nodes, 3 LLM backends, 5-step cap, and confirmation gates. End-to-end test with a simple query.

---

### Phase 3: Conversation Memory & State Management (Week 2)

**Goal:** Persistent multi-turn conversations with working memory.

1. **Redis session store**
   - Schema: `session:{session_id}` → JSON blob of `AgentState`
   - Store after each completed query (full state snapshot)
   - TTL: 24 hours from last activity
   - Operations: create session, get session, update session, delete session, list user sessions

2. **Within-session memory management**
   - Conversation history: full message list (user + assistant + tool results)
   - Sliding window: if messages exceed 20 turns, summarize older messages using the LLM
   - Working memory: updated by the Reflector node each step — a running text summary of key facts
   - Structured data: persists across turns within a session (user mentions "AAPL" → extracted entity stays in state)

3. **Session management API**
   - `POST /session/new` — create a new session, returns `session_id`
   - `GET /session/{id}` — retrieve session state (messages, working memory)
   - `DELETE /session/{id}` — destroy session
   - `GET /sessions` — list all active sessions for the user

4. **Cross-turn context**
   - Follow-up queries reference the working memory from the previous turn
   - Example: Turn 1: "Research AAPL stock" → Turn 2: "Compare it with MSFT" (agent knows "it" = AAPL from working memory)
   - Reset: "New session" clears all state

**Deliverable:** Redis-backed session persistence, multi-turn conversation with working memory, session management API.

---

### Phase 4: Error Handling & Robustness (Week 2-3)

**Goal:** The agent handles failures gracefully across all 3 LLM backends.

1. **Tool failure handling**
   - Structured error format: `ToolResult(success=False, error="Rate limited", retryable=True)`
   - Retry logic: if `retryable=True`, wait 2 seconds, retry once
   - If retry fails: pass error to the agent as a tool result → agent must re-plan
   - If 2+ tools fail in a single chain → force synthesis with partial results and a disclaimer

2. **LLM failure handling**
   - Malformed tool calls (invalid JSON, wrong tool name, missing args):
     - Parse error → re-prompt with: "Your last tool call was invalid: {error}. Please try again."
     - Counts as a step
   - Rate limits: queue and retry with exponential backoff (2s, 4s, 8s)
   - Context overflow: summarize conversation history and retry
   - **Llama 3 specific:** Open-source models produce more malformed tool calls → add a validation-and-repair step that attempts to fix common JSON errors before failing

3. **Confirmation gate handling**
   - Write operation proposed → execution paused → user sees preview
   - User approves → execute and continue
   - User rejects → agent receives "User rejected this action" → must re-plan
   - User doesn't respond within 5 minutes → auto-cancel, agent synthesizes without the write operation

4. **Timeout handling**
   - Per-tool timeout: web search 10s, code interpreter 10s, file reader 5s, notification 10s
   - Per-query timeout: 90 seconds total for the entire reasoning chain
   - On timeout: return partial results with explanation of what was cut short

5. **Robustness test suite**
   - Test: tool returns empty results → agent adapts
   - Test: tool throws exception → agent retries and adapts
   - Test: LLM produces malformed tool call → validation catches it
   - Test: agent reaches 5-step cap → synthesis triggered
   - Test: user rejects confirmation → agent re-plans
   - Test: all tests pass for all 3 LLM backends

**Deliverable:** Error handling for all failure modes, robustness test suite passing for Claude, GPT-4o, and Llama 3.

---

### Phase 5: Observability & Trace Visualization (Week 3)

**Goal:** Full visibility into every decision across all 3 LLM backends.

1. **Structured trace logging**
   - Every node execution logged:
     ```json
     {
       "trace_id": "abc-123",
       "step": 2,
       "node": "planner",
       "llm_provider": "claude",
       "input_summary": "User asked about AAPL...",
       "output": {"action": "tool_call", "tool": "web_search", "args": {...}},
       "tokens_in": 1200,
       "tokens_out": 85,
       "cost_usd": 0.004,
       "latency_ms": 1200,
       "timestamp": "2026-02-27T10:30:00Z"
     }
     ```
   - Every tool call logged: tool name, input args, full output (truncated if large), latency, success/failure
   - Store traces in Redis (same session) or a local JSON file per query

2. **Trace visualization**
   - Mermaid diagram auto-generated from trace:
     ```mermaid
     graph TD
       A[User Query] --> B[Planner: web_search]
       B --> C[Web Search: 'AAPL stock price']
       C --> D[Reflector: found price data]
       D --> E[Planner: code_interpreter]
       E --> F[Code: calculate 30-day average]
       F --> G[Reflector: computation complete]
       G --> H[Synthesizer: final answer]
     ```
   - Color-coded: planning=blue, tool=green, reflection=yellow, error=red, clarification=purple
   - Latency and cost annotated at each step
   - Rendered in Streamlit using `streamlit-mermaid` or as a collapsible HTML trace

3. **LLM comparison dashboard**
   - Side-by-side metrics for the same query run across all 3 backends:
     - Total steps used
     - Total tokens consumed
     - Total cost
     - Total latency
     - Tool selection accuracy (did it pick the right tools?)
     - Output quality (LLM-as-judge rating)
   - Aggregate metrics across the evaluation benchmark

4. **Cost tracking**
   - Per-query cost breakdown: LLM calls (by model) + tool calls (Tavily API)
   - Running dashboard: total spend by LLM provider
   - Cost alerts: flag if a single query exceeds $0.50

**Deliverable:** Structured traces for every query, Mermaid visualization in UI, LLM comparison dashboard, cost tracking.

---

### Phase 6: Evaluation (Week 3-4)

**Goal:** Quantify agent performance across all 3 LLM backends on standardized benchmarks.

1. **Benchmark setup**
   - Primary: use a subset of **GAIA** (General AI Assistants benchmark) — questions requiring tool use, multi-step reasoning, and web search
   - Secondary: adapt **ToolBench** queries to match our tool set (web search, code, files)
   - Custom supplement: 15 queries designed for our specific tools:
     - Simple (1-2 steps): "What is the current population of Tokyo?"
     - Medium (3 steps): "Find the top 3 AI papers published this month, summarize each in one sentence"
     - Complex (4-5 steps): "Research Tesla's revenue for the last 4 quarters, calculate the growth rate, and generate a chart"
     - Clarification-needed: "Compare them" (ambiguous — agent should ask "Compare what?")
     - Write operation: "Email me a summary of today's tech news" (triggers confirmation)

2. **Run evaluation across all 3 LLMs**
   - Same queries, same tools, same evaluation harness
   - Run each query 3 times per LLM (account for non-determinism)
   - Record per query: final answer, step count, tool calls, tokens, cost, latency, trace

3. **Evaluation metrics**
   - **Task completion rate:** Correct and complete answer (LLM-as-judge + manual review for ambiguous cases)
   - **Tool efficiency:** Steps used / minimum steps needed (closer to 1.0 = better)
   - **Tool selection accuracy:** Did it pick the right tool at each step? (manual labeling for ground truth)
   - **Output quality:** Structure, citations, clarity (LLM-as-judge 1-5 scale)
   - **Latency:** End-to-end time per query (p50, p95)
   - **Cost:** Total USD per query per LLM

4. **Head-to-head comparison table**

   | Metric | Claude Sonnet 4 | GPT-4o | Llama 3 8B |
   |---|---|---|---|
   | Task completion (simple) | | | |
   | Task completion (complex) | | | |
   | Tool selection accuracy | | | |
   | Tool efficiency (steps) | | | |
   | Output quality (1-5) | | | |
   | Avg latency (simple) | | | |
   | Avg latency (complex) | | | |
   | Avg cost per query | | | |
   | Malformed tool calls | | | |
   | Clarification appropriateness | | | |

5. **Failure analysis**
   - Categorize failures per LLM:
     - Wrong tool selected
     - Correct tool, wrong arguments
     - Hallucinated answer (ignored tool results)
     - Infinite loop / cycle (hit step cap without useful progress)
     - Malformed tool call (JSON parse error)
     - Failed to ask for clarification when needed
   - Which failure modes are LLM-specific? (e.g., Llama 3 may produce more malformed calls)
   - Heatmap: failure type × LLM provider

6. **Analysis report**
   - **Claude Sonnet 4:** Strengths, weaknesses, best use cases, cost profile
   - **GPT-4o:** Strengths, weaknesses, best use cases, cost profile
   - **Llama 3 8B:** Strengths, weaknesses, best use cases, cost profile (free but quality trade-offs)
   - **Recommendation:** Which LLM for which scenario (cost-sensitive, quality-critical, privacy-required)
   - **Agent architecture insights:** What worked well, what would you change

**Deliverable:** Full evaluation report with per-LLM comparison tables, failure analysis heatmap, and architecture recommendations.

---

### Phase 7: Interface & Deployment (Week 4)

**Goal:** Interactive demo with real-time agent reasoning and LLM comparison.

1. **Streamlit Chat UI**
   - Chat input with streaming agent thoughts
   - Real-time status indicators: "Planning...", "Searching the web...", "Running code...", "Reflecting..."
   - Confirmation modals: when a write operation is proposed, show the action details and approve/reject buttons
   - Expandable trace view: collapsible panel showing the full reasoning chain (Mermaid diagram + step details)
   - Tool output previews: inline display of search results, code output, charts
   - Session management: sidebar with "New Session" button, list of previous sessions
   - **LLM selector:** dropdown to switch between Claude, GPT-4o, and Llama 3 (re-runs queries with different backends)

2. **REST API (FastAPI)**
   - `POST /agent/query` — submit a query, returns final answer + trace
     ```json
     Request:  {"query": "...", "session_id": "...", "llm_provider": "claude"}
     Response: {"answer": "...", "sources": [...], "trace": {...}, "cost_usd": 0.03, "steps": 3}
     ```
   - `POST /agent/chat` — multi-turn conversation (SSE streaming)
   - `POST /agent/confirm` — approve/reject a pending write operation
   - `GET /agent/trace/{trace_id}` — retrieve a past trace
   - `GET /agent/compare` — run a query across all 3 LLMs, return comparison
   - WebSocket: `/ws/agent` — real-time streaming of agent state updates

3. **Docker Compose stack**
   ```yaml
   services:
     agent-api:        # FastAPI agent service (port 8000)
     redis:            # Session persistence (port 6379)
     streamlit:        # Chat UI (port 8501)
     ollama:           # Llama 3 local inference (port 11434, optional)
   ```

4. **Environment configuration**
   - `.env` file:
     - `ANTHROPIC_API_KEY` — Claude Sonnet 4
     - `OPENAI_API_KEY` — GPT-4o
     - `TAVILY_API_KEY` — Web search
     - `LLM_PROVIDER=claude` — Default LLM backend
     - `MAX_STEPS=5`
     - `MAX_TOKENS_PER_QUERY=50000`
     - `COST_LIMIT_PER_QUERY=0.50`
     - `SESSION_TTL_HOURS=24`
     - `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS` — For notification tool
     - `WEBHOOK_URL` — For notification tool

**Deliverable:** Working Streamlit demo + FastAPI API + Docker Compose stack. README with setup, usage, and example queries.

---

## Success Criteria

| Metric | Target |
|---|---|
| Task completion rate — simple queries (all LLMs) | > 90% |
| Task completion rate — complex queries (Claude/GPT-4o) | > 70% |
| Task completion rate — complex queries (Llama 3) | > 50% |
| Tool selection accuracy (Claude/GPT-4o) | > 85% |
| Tool efficiency (avg steps / min steps) | < 1.5x |
| Average latency — simple query | < 15 seconds |
| Average latency — complex query | < 60 seconds |
| Average cost per query (Claude/GPT-4o) | < $0.30 |
| Error rate (crashes/unhandled exceptions) | < 2% |
| Trace logging coverage | 100% of queries |
| Confirmation gates working | 100% of write operations require approval |
| Multi-turn coherence | Follow-up queries reference previous context correctly |

---

## Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| 5-step cap too tight for complex queries | Agent can't finish, returns partial answers | Design prompts to encourage efficient tool use; test on benchmark before committing cap; allow "synthesize partial" as a graceful degradation |
| Llama 3 produces many malformed tool calls | Poor completion rate for open-source backend | Add JSON repair layer; use constrained decoding if available; document the quality gap honestly in the comparison |
| Three LLM backends triple the maintenance | More code, more edge cases, more testing | Unified `LLMBackend` interface; all backend-specific logic isolated in one file per backend; shared test suite |
| Code interpreter is a security risk | Remote code execution, resource exhaustion | Docker-based sandbox; module whitelist; 10s timeout; 256MB memory cap; no network access from sandbox |
| Confirmation gates break agent flow | User doesn't respond, agent hangs | 5-minute timeout; auto-cancel and synthesize without the write operation |
| Redis session data grows large | Memory pressure | TTL enforcement; cap conversation history at 20 turns with summarization; monitor Redis memory usage |
| Tavily API rate limits | Search tool fails during evaluation runs | Implement caching for identical queries; use `search_depth="basic"` by default; batch evaluation runs with delays |
| Cost tracking inaccurate for Llama 3 | Can't compare costs fairly | Track GPU time for Llama 3 and convert to equivalent $/hour cost based on cloud GPU pricing |

---

## Tech Stack (Locked In)

| Component | Choice | Rationale |
|---|---|---|
| Agent Framework | LangGraph | Explicit state graph with full control over transitions, built-in support for human-in-the-loop |
| LLM — Tier 1 | Claude Sonnet 4 (Anthropic SDK) | Strong tool use, 200K context, consistent with RAG project |
| LLM — Tier 2 | GPT-4o (OpenAI SDK) | Best-in-class function calling, industry standard |
| LLM — Tier 3 | Llama 3 8B Instruct (Ollama, local) | Free, private, shows open-source viability and limitations |
| Web Search | Tavily API | Purpose-built for AI agents, returns clean structured output |
| Code Execution | Sandboxed Python (Docker + RestrictedPython) | Secure, controlled, supports pandas/matplotlib for data analysis |
| File Parsing | PyMuPDF (PDF) + csv/json stdlib | Lightweight, no heavy dependencies |
| Notification | SMTP / Webhook (configurable) | Simple, no vendor lock-in |
| Session State | Redis | Fast, TTL support, JSON storage, production-standard |
| Tracing | Custom structured JSON logs + Mermaid visualization | Full control, no vendor dependency; LangSmith as optional add-on |
| UI | Streamlit | Fastest path to interactive demo with streaming |
| API | FastAPI + WebSocket | Async, SSE streaming, typed schemas |
| Local Inference | Ollama | Simplest way to run Llama 3 locally with an API |
| Deployment | Docker Compose (4 services) | Single-command setup |
| Evaluation | GAIA benchmark + custom queries | Standardized + tailored to our tools |
