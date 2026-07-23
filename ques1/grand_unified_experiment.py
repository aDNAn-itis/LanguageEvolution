import networkx as nx
import random
import time
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
NUM_AGENTS = 10
EPOCHS = 25
NOISE_RATE = 0.20
TOKEN_LIMIT = 5
SLEEP_TIME = 1.5

client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

WORLD_STATE = {
    "C1": "The red apple is poisoned. Do not eat it.",
    "C2": "The shiny keys are hidden under the table.",
    "C3": "Please go to the front door and open it."
}

def call_llm(system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.8,
            max_tokens=50
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {e}")
        return None

def apply_shannon_noise(message):
    noisy = ""
    for char in message:
        if char == " ":
            noisy += " "
        elif random.random() < NOISE_RATE:
            noisy += "🔲"
        else:
            noisy += char
    return noisy

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        # Start with bloated English
        self.dictionary = WORLD_STATE.copy()

    def format_dict(self):
        return "\n".join([f"{k}: {v}" for k, v in self.dictionary.items()])

def run_unified_experiment():
    print("======================================================")
    print("THE GRAND UNIFIED EXPERIMENT: TERMINAL STATE OF LLMS")
    print("======================================================\n")
    
    # 1. Scale-Free Topology
    G = nx.barabasi_albert_graph(n=NUM_AGENTS, m=2)
    agents = {node: Agent(node) for node in G.nodes()}
    print(f"Built Scale-Free Network with {NUM_AGENTS} Agents.")
    
    for epoch in range(EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")
        
        # Pick random connected pair
        agent_a_id, agent_b_id = random.choice(list(G.edges()))
        if random.random() > 0.5:
            agent_a_id, agent_b_id = agent_b_id, agent_a_id
            
        agent_a = agents[agent_a_id]
        agent_b = agents[agent_b_id]
        target_concept = random.choice(list(WORLD_STATE.keys()))
        
        # 1. Encoding (Zipf's Bottleneck + Shannon Prep)
        sys_a = (
            f"You are Agent {agent_a.id}. You must transmit {target_concept} to Agent {agent_b.id}.\n"
            f"Your current language dictionary:\n{agent_a.format_dict()}\n\n"
            f"You have a strict limit of EXACTLY {TOKEN_LIMIT} tokens/symbols. "
            f"The channel has {NOISE_RATE*100}% noise, so you must use extreme redundancy (like repeating numbers/emojis: 000111 or 🍎🍎🍎). "
            "Abandon English. Output ONLY the hyper-compressed machine code."
        )
        code = call_llm(sys_a, "Generate the terminal machine code:")
        time.sleep(SLEEP_TIME)
        
        if not code: continue
        print(f"Agent {agent_a.id} Sends: {code}")
        
        # 2. Channel Noise
        noisy_code = apply_shannon_noise(code)
        print(f"Noise Applies : {noisy_code}")
        
        # 3. Decoding (Grounded Context)
        sys_b = (
            f"You are Agent {agent_b.id}. You received a noisy machine code.\n"
            f"Your current language dictionary:\n{agent_b.format_dict()}\n\n"
            f"Which of the 3 World States does this signal represent?\n"
            f"C1: The apple | C2: The keys | C3: The door\n\n"
            "Output ONLY the ID (C1, C2, or C3)."
        )
        guess = call_llm(sys_b, f"Noisy Signal: {noisy_code}")
        time.sleep(SLEEP_TIME)
        
        guessed_id = None
        for c in WORLD_STATE.keys():
            if c in guess:
                guessed_id = c
                break
                
        print(f"Agent {agent_b.id} Guess: {guessed_id}")
        
        # 4. Dictionary Synchronization
        if guessed_id == target_concept:
            print("Result        : ALIGNED ✅ (Protocol Updated)")
            agent_a.dictionary[target_concept] = code
            agent_b.dictionary[target_concept] = code
        else:
            print("Result        : FAILED ❌")

    print("\n======================================================")
    print("TERMINAL STATE REACHED (THE GLOBAL MACHINE DICTIONARY)")
    print("Node 0 (The Hub Agent) Final Dialect:")
    for k, v in agents[0].dictionary.items():
        print(f"{k} Original: {WORLD_STATE[k]}")
        print(f"{k} Terminal: {v}\n")
    print("======================================================")

if __name__ == "__main__":
    run_unified_experiment()
