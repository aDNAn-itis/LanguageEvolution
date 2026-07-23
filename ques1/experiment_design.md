# Experiment Design: Emergent Machine Linguistics in a Scale-Free Society

## Objective
To answer **Research Question 1**: How do LLMs transform human-readable English into a highly compressed machine language when subjected to bandwidth constraints across a scale-free multi-agent society?

## Inspiration from the Original Codebase
In the original Sakana AI `LanguageEvolution` codebase, agents possessed a `Morphology` dictionary mapping meanings to fake phonological words, and they communicated over a `NetworkX` scale-free graph. 

We will mirror this exact architecture, but replace the fake phonology with **active LLM token generation**.

---

## 1. The Architecture (The Society)

### A. The Network (`network.py`)
We will use the Python `networkx` library to generate a **Barabási–Albert scale-free graph**. 
- **Population:** 50 LLM Agents.
- **Topology:** A few "Influencer" agents will have dozens of connections, while most agents will only have 1 or 2 connections. This mirrors human social networks and forces the language to standardize around the influencers.

### B. The Agent's Brain (`agent.py`)
Each of the 50 agents is instantiated as a Python object. Unlike the previous test where we passed a fresh prompt every time, every agent now has a persistent **Memory Dictionary** (just like the `Morphology` object in the Sakana code).
```json
{
  "Concept_1 (Danger)": "The red apple is poisoned.",
  "Concept_2 (Location)": "The keys are under the table.",
  "Concept_3 (Action)": "Go to the door and open it."
}
```

---

## 2. The Evolutionary Loop (`simulation.py`)

The simulation runs for 1,000 "Epochs" (ticks of a clock). In every epoch, the following physics engine applies:

### Step 1: Selection & Encoding (The Bottleneck)
- The simulation randomly selects **Agent A** and a neighbor **Agent B**.
- The simulation orders Agent A to communicate `Concept_1`.
- **The LLM Call:** Agent A is prompted: *"You must communicate your string for Concept_1 to Agent B. However, you must compress it to be 1 token shorter than your current version."*
- Agent A generates a new mutated string (e.g., "Apple poison").

### Step 2: Transmission & Decoding (The Telephone Game)
- Agent A sends the mutated string `("Apple poison")` to Agent B.
- **The LLM Call:** Agent B is prompted with the string and a multiple-choice list of all possible concepts. *"Which concept does 'Apple poison' represent?"*

### Step 3: Adoption (The Bernoulli Trial)
- If Agent B guesses correctly, the communication is a success!
- Agent B then rolls a probability dice (just like the `adoption.py` script in the Sakana code). If it wins the roll, Agent B **overwrites** its own dictionary for `Concept_1` with Agent A's new, shorter string.
- If Agent B guesses wrong, the communication fails, and the new slang "dies" (it is not adopted).

---

## 3. What We Are Measuring (The Analysis)

By running this loop 1,000 times, we can track exactly what happens to the language. We will plot three graphs:

1. **Token Length Over Time:** We should see a mathematical curve showing the strings starting at 15 tokens and ruthlessly compressing down to 2 or 3 tokens over 1,000 epochs.
2. **Vocabulary Convergence (Homogeneity):** At Epoch 1, all 50 agents will invent different slang. But because they talk to each other, the network should eventually reach consensus. We will track how long it takes for all 50 agents to agree on the exact same compressed string for `Concept_1`.
3. **The "Influencer" Effect:** Because it is a scale-free graph, we will track if the final language was invented by one of the highly-connected "Hub" nodes and forced upon the rest of the society.

## 4. The Final Form
At Epoch 1000, we pause the simulation and print the master dictionary of the society. We will literally be able to look at the "Final Form" of the language. Will it be emojis? Will it be weird acronyms? We will finally know.
