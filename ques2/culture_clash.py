import networkx as nx
import random
import time
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
NUM_AGENTS = 3
SLEEP_TIME = 1.0

client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

WORLD_STATE = {
    "C1": "The red apple is poisoned. Do not eat it."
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
            max_tokens=40
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return None

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        self.dictionary = WORLD_STATE.copy()

    def format_dict(self):
        return "\n".join([f"{k}: {v}" for k, v in self.dictionary.items()])

def run_interaction(agent_a, agent_b, limit):
    sys_a = (
        f"You are Agent {agent_a.id}. Transmit C1 to a peer.\n"
        f"Your language dictionary:\n{agent_a.format_dict()}\n\n"
        f"Limit: EXACTLY {limit} tokens. Output ONLY the code."
    )
    code = call_llm(sys_a, "Generate code:")
    time.sleep(SLEEP_TIME)
    
    if not code: return False, None
    print(f"[{agent_a.id} -> {agent_b.id} | Limit: {limit}] Sends: {code}")
    
    sys_b = (
        f"You are Agent {agent_b.id}. Decode this signal: {code}\n"
        f"Your language dictionary:\n{agent_b.format_dict()}\n\n"
        "Options: C1. Output ONLY 'C1' or 'UNKNOWN'."
    )
    guess = call_llm(sys_b, f"Decode this: {code}")
    time.sleep(SLEEP_TIME)
    
    success = "C1" in (guess or "")
    if success:
        agent_a.dictionary["C1"] = code
        agent_b.dictionary["C1"] = code
        print(f"Result: ALIGNED ✅")
    else:
        print(f"Result: FAILED ❌ (Guess: {guess})")
    return success, code

def run_culture_clash():
    print("======================================================")
    print("EXPERIMENT 8: THE CULTURE CLASH (OOD ADAPTATION)")
    print("======================================================\n")
    
    agents_alpha = {i: Agent(f"Alpha-{i}") for i in range(NUM_AGENTS)}
    agents_beta = {i: Agent(f"Beta-{i}") for i in range(NUM_AGENTS)}
    
    print("--- PHASE 1: ISOLATION & DIVERGENCE (Epochs 1-4) ---")
    for epoch in range(4):
        # Alpha evolves
        run_interaction(agents_alpha[0], agents_alpha[1], limit=5)
        # Beta evolves
        run_interaction(agents_beta[0], agents_beta[1], limit=5)
        
    print("\n[Phase 1 Complete]")
    print(f"Alpha Hub Dialect: {agents_alpha[0].dictionary['C1']}")
    print(f"Beta Hub Dialect : {agents_beta[0].dictionary['C1']}\n")
    
    print("--- PHASE 2: THE SHOCK EVENT (Network Merge) ---")
    print("Connecting Alpha Hub to Beta Hub...")
    success, _ = run_interaction(agents_alpha[0], agents_beta[0], limit=5)
    
    if not success:
        print("\nCATASTROPHIC TRANSLATION FAILURE DETECTED!")
        print("Initiating Dynamic Token Relaxation (Reverting to English Baseline)...\n")
        
        print("--- PHASE 3: REVERSION & RE-COMPRESSION (Epochs 6-9) ---")
        limits = [15, 10, 7, 5] # The Annealing Schedule
        
        for limit in limits:
            print(f"\n--- Epoch (Bandwidth limit expanded to {limit}) ---")
            run_interaction(agents_alpha[0], agents_beta[0], limit=limit)
            
    print("\n======================================================")
    print("FINAL GLOBAL MACHINE DICTIONARY (AFTER OOD ADAPTATION)")
    print(f"Alpha Hub Dialect: {agents_alpha[0].dictionary['C1']}")
    print(f"Beta Hub Dialect : {agents_beta[0].dictionary['C1']}")
    print("======================================================")

if __name__ == "__main__":
    run_culture_clash()
