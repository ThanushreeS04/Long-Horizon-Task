# Related Work and Limitations: Memory Management Module

Thanushree · Individual major project, AI Agents for Long-Horizon Tasks · Draft for the Phase-2 report, December 2026

*Items in \[square brackets\] are placeholders for results that do not exist yet. Fill them in only from real runs.*

## 1. Positioning

This project builds a Manage-Execute-Audit (MEA) agent for long-horizon software tasks. Its research focus is memory management: deciding what an agent keeps, what it shows the model at each step, and what it can safely reuse after a crash or a long run. The memory module extends a working JSON task-state store with typed memory items, relevance-ranked retrieval under a hard character budget, lesson capture from failed attempts, and optional grounding in repository files. The work is a small, dependency-free system evaluated on controlled tasks. It is not a replacement for the large benchmark-scale systems discussed below.

## 2. Related work

### 2.1 Context management for long trajectories

The simplest strategies shrink what the model sees. Observation masking hides older tool outputs outside a rolling window, and the “complexity trap” study reports that this simple approach can match LLM summarisation on efficiency (Lindenbauer et al., 2025). Prompt-compression methods such as LLMLingua shorten the text itself (Jiang et al., 2023). MemGPT treats the context window like main memory and pages information to and from external storage (Packer et al., 2023). More recent work organises history around subtasks (Context-Folding, Sun et al., 2025; Context as a Tool, Liu et al., 2025) or keeps recoverable history outside the active window (Self-GC, Hao et al., 2026).

**Relation to this project.** The bounded-context builder in the base system is a recency-and-budget method of this family. The retriever added here keeps the same hard budget but chooses by relevance, importance and recency, and it reports which items were dropped so they can be recalled by id. A recency-drop baseline and a relevance-ranked retriever are compared in Section 4.

### 2.2 Agent memory systems

Generative Agents store experiences and retrieve them by a mix of recency, importance and relevance (Park et al., 2023), which is the same scoring idea used by the retriever here. Reflexion stores verbal reflections after failures to improve later attempts (Shinn et al., 2023). Mem0 extracts and updates salient memories (Chhikara et al., 2025), A-MEM links memory notes into a network (Xu et al., 2025), and Zep tracks when facts are valid while keeping superseded ones (Rasmussen et al., 2025). Long-term conversational memory is evaluated by benchmarks such as LongMemEval (Wu et al., 2025).

**Relation to this project.** Lessons from failed steps follow the Reflexion idea, but are extracted by rule from test output instead of written by a model. Supersession of old facts follows the Zep idea in a much simpler form. None of these general-purpose systems is evaluated here.

### 2.3 Memory as execution state

Recent work argues that long-horizon memory should track task state, not only store text. MAGE keeps a hierarchical state tree with validation and rollback, and reports higher task success and lower token use on MemoryArena (Chen et al., 2026). Ledger tracks how fresh observations are to avoid redundant actions (Wang et al., 2026, as described by Xu et al., 2026).

MemTrace is the closest work to this project (Xu et al., 2026). For coding agents it seals completed work into immutable traces bound to repository files, symbols and tests, links them in a graph with depend, verify, correct and supersede relations, offloads trace bodies behind short anchors, and checks whether evidence still applies to the current repository before restoring it. The authors report gains over native context management, observation masking and RepoGraph on DeepSWE, SWE-EVO and SWE-Milestone with a strong backbone model. They also report that, in their analysed trajectories, 57.0% of file-bound traces later saw a change to a bound file. This supports the idea that stored evidence goes stale as a repository changes. Their code is released at github.com/theseus-labs-rsi/MemTrace.

**Relation to this project.** The base system already treats memory as state: verified progress, journaled attempts, checkpoints and an independent auditor. The modules added here follow MemTrace’s ideas at a small scale (anchors with offloaded bodies, evidence validated against file hashes before reuse, supersession), but they do not implement its trace graph or repository graph, and they have not been tested on its benchmarks.

### 2.4 Repository-level coding agents and code graphs

SWE-bench defines repository-level issue resolution (Jimenez et al., 2024). SWE-agent and Agentless are two representative systems, one interactive and one a fixed pipeline (Yang et al., 2024; Xia et al., 2024). RepoGraph and related methods build graphs of files and symbols to support localisation (Ouyang et al., 2025). The repo-map and file-localisation helper here is a lightweight, text-based counterpart that uses file paths and function and class signatures.

## 3. Status of each component

The table separates what is part of the running agent from what exists only as a tested module. Use it as written in the report.

| Component | Status |
| --- | --- |
| JSON task state, bounded context, compaction, checkpoints, journal, auditor, replanning | Base system, working and tested |
| Typed memory items, BM25 plus recency plus importance retrieval, dropped-item reporting | Implemented, unit-tested, wired into the agent loop through an optional hook |
| Lessons from failed attempts, including pytest failure parsing | Implemented, unit-tested, wired through the same hook |
| Strict and open retrieval modes | Implemented, unit-tested, wired through the hook |
| Trace offload with validated recall by id | Implemented and unit-tested, not yet called by the agent loop |
| File hashing, repo map, file localisation, staleness marking | Implemented and unit-tested, not yet called by the agent loop |
| Supersession of old facts | Implemented and unit-tested, not yet used by the hook |
| Adaptive budget and token-provenance labels | Implemented and unit-tested, not yet called by the agent loop |
| Embedding retrieval, graph relations between traces, revalidation against the live repository during a run | Not implemented |

## 4. Evidence so far

**Retrieval ablation (synthetic).** One needed early fact was placed among filler facts, with 8 different topics, task lengths of 40 and 80 steps and a budget of 800 to 1000 characters. The recency-drop baseline recalled the needed fact in 0 of 8 cases in every setting. The relevance-ranked retriever recalled it in 8 of 8, with a smaller context. This shows the mechanism behaves as designed on a controlled case. It does not measure model behaviour.

**Token overhead (mock model).** On the mock model with 30% of first attempts forced to fail, the strict hook raised input tokens by roughly 15 to 20 percent and the open hook by roughly 90 to 100 percent, with no change in completion. The mock ignores its prompt, so this is a cost measurement only.

**Real-model comparison.** \[Insert the table from memory\_hook\_bench.py on Ollama: model name, sizes, trials, completion, rejected attempts, input tokens. State the number of trials and report counts, not significance.\]

## 5. Limitations

- **No real-model result yet.** Whether memory in the prompt improves success with a real local model is unmeasured. \[Update after the Ollama run.\]
- **Controlled, mostly simulated tasks.** The benchmark tasks are generated and the environment is simulated. Nothing in the memory comparison runs against a real repository with tests as the check.
- **The auditor cannot judge truth.** Verification is rule-based and checks format and required codes, not whether statements are correct.
- **Strict mode is a workaround, not a result.** The auditor flags a step as suspect if its output contains the code of an unrelated step. In strict mode the hook therefore only injects lessons and facts the step is allowed to use. This protects the existing integrity check but limits what memory can contribute on these tasks. Open mode is intended for real repository tasks, where that check does not apply, and its benefit is untested.
- **Fixed ranking weights.** The relevance, recency and importance weights were chosen by hand and have not been tuned or ablated.
- **Keyword retrieval only.** BM25 matches words, so it misses paraphrases. No embedding comparison was run.
- **Dropped items cannot yet be fetched by id from the prompt.** The hook reports that older items were not shown, but the executor has no call to request one.
- **Small samples.** Trial counts are small. Results should be reported as counts with the setup stated, not as statistically significant differences.
- **Estimated tokens.** Token counts are estimated from text length unless the model backend reports its own numbers. The two kinds should never be mixed in one table.
- **Scale.** Memory is stored in JSON files and rewritten on save, which is fine at this scale but not for many tasks or concurrent runs.
- **Not compared with MemTrace or MAGE.** Those systems use different benchmarks and much stronger models. No head-to-head result exists, and none should be implied.

## 6. Likely viva questions

1. **Why BM25 and not embeddings?** It needs no dependencies or model calls, is fast and inspectable, and is a strong lexical baseline for code-related text. Embeddings are listed as future work and are not claimed to be worse.
2. **Why those ranking weights?** They were set by hand. Tuning them is future work, and the ablation harness is where it would be done.
3. **What if memory holds a wrong or outdated fact?** Supersession and file-hash staleness checks exist as modules, but they are not yet used by the agent loop. This is a stated limitation.
4. **How is this different from MemTrace?** MemTrace binds immutable traces to repository entities, links them in a graph and validates them before reuse, and is evaluated on large benchmarks. This project borrows the anchor and validity ideas at small scale and evaluates on controlled tasks.
5. **Does it actually help?** \[Answer from the Ollama results. If the gain is small or absent, say so and explain what the data show.\]

## 7. References

Bibliographic details below were checked against the reference list of the MemTrace paper in this session. Open each source before final submission, and read directly any paper you cite beyond the sentence given here.

- Chen, Y. et al. (2026). Beyond semantic organization: Memory as execution state management for long-horizon agents. arXiv:2606.06090.
- Chhikara, P. et al. (2025). Mem0: Building production-ready AI agents with scalable long-term memory. arXiv:2504.19413.
- Hao, X. et al. (2026). Self-GC: Self-governing context for long-horizon LLM agents. arXiv:2607.00692. *(Described here from MemTrace’s summary, not read directly.)*
- Jiang, H. et al. (2023). LLMLingua: Compressing prompts for accelerated inference of large language models. EMNLP 2023.
- Jimenez, C. E. et al. (2024). SWE-bench: Can language models resolve real-world GitHub issues? ICLR 2024.
- Lindenbauer, T. et al. (2025). The complexity trap: Simple observation masking is as efficient as LLM summarization for agent context management. arXiv:2508.21433.
- Liu, S. et al. (2025). Context as a tool: Context management for long-horizon SWE-agents. arXiv:2512.22087.
- Ouyang, S. et al. (2025). RepoGraph: Enhancing AI software engineering with repository-level code graph. ICLR 2025.
- Packer, C. et al. (2023). MemGPT: Towards LLMs as operating systems. arXiv:2310.08560.
- Park, J. S. et al. (2023). Generative agents: Interactive simulacra of human behavior. UIST 2023. arXiv:2304.03442.
- Rasmussen, P. et al. (2025). Zep: A temporal knowledge graph architecture for agent memory. arXiv:2501.13956.
- Shinn, N. et al. (2023). Reflexion: Language agents with verbal reinforcement learning. NeurIPS 2023. arXiv:2303.11366.
- Sun, W. et al. (2025). Scaling long-horizon LLM agent via context-folding. arXiv:2510.11967.
- Wang, Z. et al. (2026). Turning interaction history into execution state: A runtime layer for long-horizon coding agents. arXiv:2608.00808. *(Described here from MemTrace’s summary, not read directly.)*
- Wu, D. et al. (2025). LongMemEval: Benchmarking chat assistants on long-term interactive memory. ICLR 2025.
- Xia, C. S. et al. (2024). Agentless: Demystifying LLM-based software engineering agents. arXiv:2407.01489.
- Xu, H. et al. (2026). MemTrace: State-consistent memory for long-horizon coding agents. arXiv:2610.04838.
- Xu, W. et al. (2025). A-MEM: Agentic memory for LLM agents. arXiv:2502.12110.
- Yang, J. et al. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. NeurIPS 2024.
