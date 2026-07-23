# Experiment Design 3: Grounded Language Evolution

## Objective
To solve the "Hallucination Drift" observed in Experiment 2 by introducing **Environmental Grounding**, **Bandwidth Annealing**, and a **Stateful Dictionary**. This will prove that LLMs can successfully invent a stable machine language when given the correct evolutionary physics.

## The 3 Conditions for Success

### 1. Environmental Grounding (The Boundary)
Agent B will no longer hallucinate sentences from an infinite latent space. Both agents exist in a shared "World State" consisting of 3 specific concepts. Agent B must decode Agent A's emojis by picking one of the 3 discrete concepts (Multiple Choice). This grounds the language in physical reality.

### 2. Bandwidth Annealing (Curriculum Learning)
We will not jump to a 5-token limit instantly. The simulation runs for 12 epochs. The token limit slowly drops:
- Epochs 1-3: 15 tokens
- Epochs 4-6: 10 tokens
- Epochs 7-9: 7 tokens
- Epochs 10-12: 5 tokens
This allows the agents to anchor emojis to concepts while still having English as a safety net.

### 3. The State Dictionary (Memory)
Agents maintain a permanent `Shared Memory`. If Agent A sends a code and Agent B successfully decodes it, that code is permanently locked into their dictionary for that concept. In future epochs, they must build off their successful dictionary entries rather than starting from scratch.

## Expected Results
By combining these three mechanics (borrowed from the Sakana AI paper), we expect the agents to completely abandon English and converge on a 100% accurate, highly stable 5-token cipher.
