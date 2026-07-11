# Implementation Brainstorming: Merging Lossfunk Research with Sakana AI Codebase

This file tracks our active brainstorming on how to physically implement the new AGI compression/bottleneck ideas (from `research_idea.md`) into the existing Sakana AI LanguageEvolution engine (which we mapped in `agent_responses_only.md`).

---

## 🧠 Brainstorming Session 1: Llama-3 vs MARL and Implementation Paths

**The Problem:** 
LLMs already have human slang and Shakespeare embedded in their training weights. They won't "invent" compression naturally; they will just pull existing shortcuts from their training.

**The Solution:**
Pivoting to MARL (Multi-Agent Reinforcement Learning) Encoder-Decoder networks that communicate purely in abstract math vectors.

### How to execute this inside the Sakana AI architecture:

**Path 1: The Hybrid "Discrete" Approach (Easier PoC)**
*   **The Idea:** We use the existing Sakana AI engine but hack the strings.
*   **The Implementation:** We initialize the agents' `Morphology` dictionary with artificially long, bloated random strings (e.g., `form="abcxyz123"`). We then rewrite `core/adoption.py` to add the penalty equation `Loss = E_error + (λ × L)`. The agents will mathematically reject long strings and adopt shorter ones, proving the concept without needing to build custom neural networks.

**Path 2: The Pure MARL Vector Approach (Harder, but a bigger discovery)**
*   **The Idea:** We strip out the string-based dictionaries entirely.
*   **The Implementation:** We replace the dictionaries with actual PyTorch Encoder-Decoder neural networks. The agents pass continuous vectors (tensors) across the network, and the bottleneck physically deletes dimensions from the tensor during transmission (simulating Shannon's Noisy Channel). This is a heavy lift but avoids all LLM data-leakage bias.
