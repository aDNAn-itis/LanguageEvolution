# Experiment Design 4: Shannon's Noisy Channel & Redundancy

## Objective
To test the hypothesis proposed in the correspondence with Dr. Richard Sproat: Human languages require **Redundancy** to combat acoustic noise (Shannon's Information Theory), balancing out Zipf's Principle of Least Effort (compression). What happens if we introduce a "Noisy Channel" to our AI simulation?

## The Mechanics
We will use the same Grounded Alignment Loop from Experiment 3, but we will remove the strict 5-token limit and introduce a **Transmission Noise Engine**.

### 1. The Noisy Channel
When Agent A sends its slang cipher to Agent B, it must pass through a noisy channel. There is a **30% probability** that any given token or emoji in the message is randomly deleted or corrupted before it reaches Agent B.

### 2. Zipf's Law vs. Shannon's Law
- **Zipf's Pressure:** Agent A is instructed to be as efficient as possible (compress the message).
- **Shannon's Pressure:** If Agent A compresses the message too much (e.g., sending just `🍎`), and that single token is deleted by the noise, the communication fails and the slang dies.

## Expected Results
According to Information Theory, to ensure the message survives the noise, Agent A must invent **Redundancy**. Instead of the hyper-compressed `🍎🔴` we saw in Experiment 3, we expect the language to actually *expand* and become repetitive (e.g., `🍎🍎🍎🔴🔴🔴`) so that even if a few tokens are destroyed, Agent B can still understand the core meaning. 

This will prove that structural redundancy in language is a computable mathematical reaction to environmental noise!
