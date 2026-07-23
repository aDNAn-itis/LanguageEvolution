# Experiment Design 2: The Token Optimizer (Active Negotiation)

## Objective
To test how two LLMs (Agent A and Agent B) actively negotiate and invent a shared "5-token" machine code to represent a complex English sentence through a continuous feedback loop.

## The Bottleneck Mechanics
Unlike the previous scale-free network where words slowly compressed by 1 token at a time, this experiment forces an immediate and strict **5-token limit**. 

### The Evolutionary Alignment Loop
1. **The Secret Prompt:** Agent A is given a complex 20-word English instruction.
2. **First Attempt (Encoding):** Agent A must generate exactly 5 tokens (words, symbols, emojis, or gibberish) to send to Agent B.
3. **The Decoding:** Agent B receives the 5 tokens and tries to reconstruct the original instruction, generating a full sentence.
4. **The Feedback (Gradient Update):** Agent B sends its reconstruction back to Agent A.
5. **The Optimization:** Agent A compares Agent B's reconstruction to the *true* Secret Prompt. Agent A realizes where Agent B got confused. In the next Epoch, Agent A adjusts its 5 tokens to "fix" the misunderstanding.

By looping this process, we can literally watch the two LLMs invent a shared, highly optimized cipher. Agent A learns exactly which emojis or obscure tokens trigger the correct concepts inside Agent B's latent space.

## What We Are Measuring
1. **Semantic Loss:** Does the reconstructed sentence get closer to the Secret Prompt over time?
2. **The Final Cipher:** What are the final 5 tokens that perfectly trigger the correct English sentence in Agent B? Will it be 5 random ASCII characters? 5 emojis? We will find out.
