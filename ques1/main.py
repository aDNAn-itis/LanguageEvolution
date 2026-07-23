import networkx as nx
import random
import time
import os
import matplotlib.pyplot as plt
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
NUM_AGENTS = 10
EPOCHS = 30
ADOPTION_PROBABILITY = 0.8
SLEEP_BETWEEN_CALLS = 1.5 # To avoid Groq rate limits

# Groq API Setup
client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

# The foundational knowledge every agent starts with
BASE_CONCEPTS = {
    "C1": "The red apple is poisoned and dangerous.",
    "C2": "The shiny keys are hidden under the wooden table.",
    "C3": "Please go to the front door and open it immediately."
}

def call_llm(system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=50
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {e}")
        return None

# ==========================================
# AGENT DEFINITION
# ==========================================
class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        # Every agent starts with the bloated English version of the concepts
        self.dictionary = BASE_CONCEPTS.copy()

    def encode(self, concept_id):
        """Compress the current string for the concept into something shorter."""
        current_string = self.dictionary[concept_id]
        current_word_count = len(current_string.split())
        target_words = max(1, current_word_count - 1) # Force compression by 1 word
        
        sys_prompt = (
            f"You are Agent {self.id} in a network. You must transmit a concept to another agent. "
            f"You are under a bandwidth constraint. You must compress the following string into EXACTLY {target_words} words or emojis. "
            "It must retain enough semantic meaning for someone to guess the original concept. "
            "Output ONLY the compressed string. No quotes, no explanations."
        )
        mutated_string = call_llm(sys_prompt, f"String to compress: {current_string}")
        return mutated_string if mutated_string else current_string

    def decode(self, received_string):
        """Guess which concept ID the string represents."""
        options = "\n".join([f"{k}: {v}" for k, v in BASE_CONCEPTS.items()])
        sys_prompt = (
            f"You are Agent {self.id}. You received a compressed slang message from a neighbor. "
            f"Which of the following original concepts does it represent?\n\n{options}\n\n"
            "Output ONLY the exact ID (e.g., C1, C2, or C3)."
        )
        guess = call_llm(sys_prompt, f"Received message: {received_string}")
        
        if guess:
            for c_id in BASE_CONCEPTS.keys():
                if c_id in guess:
                    return c_id
        return None

# ==========================================
# SIMULATION ENGINE
# ==========================================
class Simulation:
    def __init__(self, num_agents):
        print(f"Building Scale-Free Network with {num_agents} Agents...")
        # Barabasi-Albert graph (Hubs and spokes)
        self.graph = nx.barabasi_albert_graph(n=num_agents, m=2)
        
        self.agents = {}
        for node in self.graph.nodes():
            self.agents[node] = Agent(agent_id=node)
            
        self.history_lengths = {c_id: [] for c_id in BASE_CONCEPTS.keys()}

    def record_stats(self):
        """Calculate the average length of the strings across the society for each concept."""
        for c_id in BASE_CONCEPTS.keys():
            avg_len = sum(len(a.dictionary[c_id].split()) for a in self.agents.values()) / NUM_AGENTS
            self.history_lengths[c_id].append(avg_len)

    def run(self, epochs):
        print("\nStarting Iterated Learning Evolution Loop...\n")
        
        for epoch in range(epochs):
            # 1. Pick a random edge (Agent A talking to Agent B)
            edges = list(self.graph.edges())
            agent_a_id, agent_b_id = random.choice(edges)
            
            # Make it directional randomly
            if random.random() > 0.5:
                agent_a_id, agent_b_id = agent_b_id, agent_a_id
                
            agent_a = self.agents[agent_a_id]
            agent_b = self.agents[agent_b_id]
            
            # 2. Pick a random concept to talk about
            concept_id = random.choice(list(BASE_CONCEPTS.keys()))
            
            print(f"Epoch {epoch+1}/{epochs} | Agent {agent_a.id} -> Agent {agent_b.id} about {concept_id}")
            
            # 3. Encoding (Bottleneck)
            encoded_message = agent_a.encode(concept_id)
            time.sleep(SLEEP_BETWEEN_CALLS)
            
            if not encoded_message:
                continue
                
            # 4. Decoding
            guessed_concept = agent_b.decode(encoded_message)
            time.sleep(SLEEP_BETWEEN_CALLS)
            
            # 5. Adoption Trial
            if guessed_concept == concept_id:
                # Success! Agent B understands.
                # Bernoulli trial for adoption
                if random.random() < ADOPTION_PROBABILITY:
                    agent_b.dictionary[concept_id] = encoded_message
                    print(f"  [SUCCESS] '{encoded_message}' adopted by Agent {agent_b.id}!")
                else:
                    print(f"  [UNDERSTOOD] but Agent {agent_b.id} refused to adopt the slang.")
            else:
                print(f"  [FAILED] Agent {agent_b.id} guessed {guessed_concept}. Communication failed.")

            self.record_stats()

        self.plot_results()
        self.print_final_dictionary()

    def plot_results(self):
        plt.figure(figsize=(10, 6))
        for c_id, lengths in self.history_lengths.items():
            plt.plot(lengths, label=f"Concept {c_id}")
            
        plt.title("Evolutionary Compression of Language Over Time")
        plt.xlabel("Epochs")
        plt.ylabel("Average Words per Concept across Society")
        plt.legend()
        plt.grid(True)
        plt.savefig("language_compression_chart.png")
        print("\nSaved chart to language_compression_chart.png")

    def print_final_dictionary(self):
        print("\n" + "="*50)
        print("FINAL MACHINE DICTIONARY (Node 0 - Hub Agent)")
        print("="*50)
        hub_agent = self.agents[0]
        for c_id, string in hub_agent.dictionary.items():
            print(f"{c_id} Original : {BASE_CONCEPTS[c_id]}")
            print(f"{c_id} Final Slang: {string}\n")

if __name__ == "__main__":
    sim = Simulation(NUM_AGENTS)
    sim.run(EPOCHS)
