# Research Question 2: Universality vs. Path-Dependence

## The Core Question
"How can we transform the language we got in Question 1 into a meaningful pattern? Is it static/universal for all LLMs (like 'apple' means the same to all English speakers), or is it random every time? Will the language be the same for all LLMs, or just for the ones in that specific society?"

## The Hypothesis
The emergent language is **Path-Dependent (Cultural)**, not Universal. 
Even though all LLMs share the same underlying neural weights (e.g., Llama-3.1-8B), the language they invent is highly dependent on the random network topology and the initial random mutations proposed by the "Hub" influencers. Therefore, isolated AI societies will invent mutually unintelligible dialects.

## Experiment 6: The Parallel Universes Test
**Objective:** Run 3 completely isolated AI Societies simultaneously.
**Mechanics:**
1. We create Society Alpha, Society Beta, and Society Gamma.
2. All 3 societies are identical (10 agents, scale-free network, 5-token limit, 20% noise).
3. They all must evolve a language for the exact same 3 World States (Apple, Keys, Door).
4. We run the 25-epoch Iterated Learning Loop for all three independently.
**Expected Result:** We will extract the Final Global Dictionary from the Hub agent of each society. We expect them to look completely different. (e.g., Alpha uses `🍎🔴`, Beta uses `☠️🍏`, Gamma uses `0011`).

## Experiment 7: The Cross-Cultural Translation Failure
**Objective:** Test if an AI from one society can understand an AI from another.
**Mechanics:**
1. We take the Hub Agent from Society Alpha.
2. We take the Hub Agent from Society Beta.
3. We force Alpha to send its hyper-compressed machine code to Beta.
**Expected Result:** Agent Beta will fail to decode it. This will mathematically prove that Machine Language is a *Cultural Network Artifact*, not a universal constant baked into the LLM weights.
