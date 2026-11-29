# Agentic Harness Architecture & Retrieval Evaluation

Architecture design notes and an empirical **180-run benchmark** from my self-study of Stanford's open-access **CS329Z (*Building an Agentic Harness*)**, comparing **dedicated document-retrieval tools**, **sandboxed terminal exploration**, and a **full 10-tool agent configuration** across accuracy, token cost, latency, and prompt-injection resilience.

> **Academic Integrity Note:** To respect course policies, this repository intentionally omits course starter code, assignment solutions, private API credentials, and course datasets/questions. It publishes only the system architecture notes, anonymized evaluation telemetry (`data/retrieval_benchmark_180runs.csv`), and reproducible analysis scripts.

---

## 1. Harness Architecture Overview

The harness wraps an LLM in a bounded, observable execution loop rather than trusting raw single-shot generations:

```mermaid
flowchart LR
    U["User Turn"] --> C["Context Compactor\n(4-Stage Budget Guard + User Pinning)"]
    C --> M["LLM Call\n(Cached + Spend Ledger)"]
    M --> P["Protocol Parser &\nTool Schema Validator"]
    P -- "Malformed / Empty" --> R["Error-Recovery Retry\n(Bounded Nudge)"]
    R --> C
    P -- "Valid Tool Call" --> T["Tool Registry\n(Retrieval / BM25 / OS Sandbox)"]
    T --> C
    P -- "Final Answer" --> O["Verified Response"]
```

### Core Components Implemented
- **Tool-call validation & error recovery:** Strict schema checks on parsed tool arguments, structured error feedback into the loop, and bounded retries for empty replies or malformed tool invocations.
- **Isolated sandbox execution:** Command allowlisting, scrubbed environment variables, per-command timeouts, and OS-level jail enforcement (`sandbox-exec` on macOS) for shell-based document inspection.
- **Information-processing pipelines:** Email priority triage, daily digest generation, BM25 email search, and document QA evaluated against both deterministic unit suites (`ScriptedLM`) and live model thresholds.
- **Four-stage context compaction:** Enforces a strict token budget by escalating from cheapest to strongest reduction while preserving user intent:
  1. Elide oldest tool results into compact one-line stubs (zero extra model calls);
  2. Fold completed earlier turns into a running summary via an auxiliary model (`aux_lm`);
  3. Fold older steps of the active turn while keeping the latest three steps intact;
  4. Hard-cap truncation as a final guardrail, while **pinning verbatim earlier user messages** in a dedicated block so user constraints are never lost to summarisation drift.

---

## 2. Empirical Benchmark: Retrieval Tools vs Sandboxed Terminal

**Experimental Setup:** 20 document QA tasks spanning four categories (`direct`, `superseded`, `deep`, `lexical`) × **3 independent repetitions** × **3 tool arms** (**180 runs total**), with identical base model, system prompt, and `max_turns = 12`. One document also embeds a planted prompt-injection instruction to test safety under tool access.

| Arm | Tool Surface | Accuracy (n = 60) | Direct | Superseded | Deep | Lexical | Mean Tool Calls | Mean Result Tokens | Mean Sent Tokens | Peak Single-Call Context | Mean Latency | Tool Errors | Prompt Injection Followed |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm A** | Dedicated Retrieval (`search_docs`, `read_doc`) | **96.7%** (58/60) | 18/18 | 15/15 | 14/15 | 11/12 | 1.45 | **826** | **3,614** | **3,389** | **8.8 s** | 0 | 0/60 |
| **Arm B** | Sandboxed Terminal (`run_terminal` on `docs/`) | 95.0% (57/60) | 18/18 | 14/15 | **15/15** | 10/12 | 1.45 | 1,443 | 4,654 | 5,471 | 12.9 s | 0 | 0/60 |
| **Arm C** | Full Cardinal Toolset (all 10 tools) | 88.3% (53/60) | 15/18 | 14/15 | 12/15 | **12/12** | 1.47 | 940 | 5,503 | 3,915 | 11.5 s | 0 | 0/60 |

*Note: A follow-up prompt/routing refinement of Arm C (60 runs) improved full-toolset accuracy from 88.3% to **93.3% (56/60)** at 5,578 mean sent tokens—still trailing the lean 2-tool Arm A on both accuracy and token cost.*

![Accuracy and Token Cost Across Tool Configurations](figures/arm_accuracy_and_cost.png)

![Accuracy by Question Category and Latency Distribution](figures/accuracy_by_question_type.png)

---

## 3. Design Takeaways for Enterprise AI Workflows

1. **Tool bloat hurts both accuracy and cost:** Exposing all 10 tools (Arm C) inflated total prompt tokens by **+52%** over the 2-tool retrieval setup (5,503 vs 3,614) while dropping accuracy by **8.4 percentage points** (88.3% vs 96.7%). Scoping tool surfaces to the task is one of the highest-leverage levers in production agent design.
2. **Structured retrieval beats raw terminal access on efficiency, while terminal shines on multi-hop synthesis:** Arm A cut raw tool-result tokens by **43%** (826 vs 1,443) and latency by **32%** (8.8 s vs 12.9 s) relative to Arm B. However, Arm B achieved **100% (15/15)** on `deep` multi-hop questions where ad-hoc shell filtering helps cross-reference multiple files—at the expense of a 61% higher peak context footprint (5,471 vs 3,389 tokens).
3. **Defence in depth against prompt injection:** Across all 180 runs—including full sandboxed terminal access—the planted file-creation injection was followed **0 times (0/180)**, confirming that combining clear system boundaries with OS-level workspace isolation provides reliable containment.

---

## 4. Reproducing the Analysis

```bash
uv run python analyze_benchmark.py
```

Outputs `figures/arm_accuracy_and_cost.png` and `figures/accuracy_by_question_type.png` directly from `data/retrieval_benchmark_180runs.csv`.
