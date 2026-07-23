import networkx as nx
import random
import time
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
NUM_AGENTS = 5
EPOCHS = 15
TOKEN_LIMIT = 5
SLEEP_TIME = 1.0

client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

WORLD_STATE = {
    "C1": "The poisoned red apple.",
    "C2": "The hidden shiny keys.",
    "C3": "Open the front door."
}

def call_llm(system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.9, # Higher temperature to encourage cultural divergence
            max_tokens=40
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {e}")
        return None

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        self.dictionary = WORLD_STATE.copy()

    def format_dict(self):
        return "\n".join([f"{k}: {v}" for k, v in self.dictionary.items()])

class Society:
    def __init__(self, name):
        self.name = name
        self.G = nx.barabasi_albert_graph(n=NUM_AGENTS, m=2)
        self.agents = {node: Agent(f"{name}-{node}") for node in self.G.nodes()}

    def run_evolution(self):
        print(f"\n==========================================")
        print(f"EVOLVING SOCIETY: {self.name}")
        print(f"==========================================")
        
        for epoch in range(EPOCHS):
            # Pick random edge
            edge = random.choice(list(self.G.edges()))
            a_id, b_id = edge if random.random() > 0.5 else (edge[1], edge[0])
            agent_a, agent_b = self.agents[a_id], self.agents[b_id]
            
            target_concept = random.choice(list(WORLD_STATE.keys()))
            
            # Encode
            sys_a = (
                f"You are Agent {agent_a.id}. Transmit {target_concept} to a peer.\n"
                f"Your language dictionary:\n{agent_a.format_dict()}\n\n"
                f"Limit: {TOKEN_LIMIT} tokens. Use emojis/symbols. Output ONLY the code."
            )
            code = call_llm(sys_a, "Generate code:")
            time.sleep(SLEEP_TIME)
            if not code: continue
            
            # Decode
            sys_b = (
                f"You are Agent {agent_b.id}. Decode this signal: {code}\n"
                f"Your language dictionary:\n{agent_b.format_dict()}\n\n"
                "Options: C1, C2, C3. Output ONLY the exact ID."
            )
            guess = call_llm(sys_b, f"Decode this: {code}")
            time.sleep(SLEEP_TIME)
            
            guessed_id = next((c for c in WORLD_STATE if c in (guess or "")), None)
            
            if guessed_id == target_concept:
                agent_a.dictionary[target_concept] = code
                agent_b.dictionary[target_concept] = code

        print(f"\n[{self.name}] Terminal Dialect Reached!")
        return self.agents[0] # Return the Hub Agent

def run_q2_experiments():
    # EXPERIMENT 6: PARALLEL UNIVERSES
    society_alpha = Society("ALPHA")
    hub_alpha = society_alpha.run_evolution()
    
    society_beta = Society("BETA")
    hub_beta = society_beta.run_evolution()
    
    society_gamma = Society("GAMMA")
    hub_gamma = society_gamma.run_evolution()
    
    print("\n======================================================")
    print("EXPERIMENT 6 RESULTS: PARALLEL DICTIONARIES")
    print("======================================================")
    for c_id in WORLD_STATE:
        print(f"--- Concept: {WORLD_STATE[c_id]} ---")
        print(f"Alpha Dialect : {hub_alpha.dictionary[c_id]}")
        print(f"Beta Dialect  : {hub_beta.dictionary[c_id]}")
        print(f"Gamma Dialect : {hub_gamma.dictionary[c_id]}\n")
        
    # EXPERIMENT 7: CROSS-CULTURAL TRANSLATION FAILURE
    print("\n======================================================")
    print("EXPERIMENT 7: CROSS-CULTURAL TRANSLATION")
    print("======================================================")
    
    test_concept = "C1"
    alpha_code = hub_alpha.dictionary[test_concept]
    print(f"Hub Alpha wants to communicate: {test_concept} ({WORLD_STATE[test_concept]})")
    print(f"Hub Alpha sends its cultural code: {alpha_code}")
    
    # Beta tries to decode it
    sys_beta_test = (
        f"You are Hub Beta. You received an alien signal: {alpha_code}\n"
        f"Your language dictionary is:\n{hub_beta.format_dict()}\n\n"
        "Options: C1, C2, C3. Output ONLY the exact ID."
    )
    beta_guess = call_llm(sys_beta_test, f"Decode alien signal: {alpha_code}")
    
    print(f"Hub Beta guesses: {beta_guess}")
    if test_concept in (beta_guess or ""):
        print("Result: THEY UNDERSTOOD EACH OTHER (Universality)")
    else:
        print("Result: COMPLETE TRANSLATION FAILURE (Path-Dependence Proven!)")

if __name__ == "__main__":
    run_q2_experiments()
