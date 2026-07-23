import time
import random
import matplotlib.pyplot as plt
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
# Annealing schedule: [15, 15, 15, 10, 10, 10, 7, 7, 7, 5, 5, 5]
LIMITS = [15, 15, 15, 10, 10, 10, 7, 7, 7, 5, 5, 5]
SLEEP_TIME = 2

client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

WORLD_STATE = {
    "C1": "The red apple is in the top right corner of the wooden table. Do not eat it, it is poisoned.",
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

def run_grounded_experiment():
    print("======================================================")
    print("STARTING EXPERIMENT 3: GROUNDED LANGUAGE EVOLUTION")
    print("======================================================\n")
    
    # Condition 3: The State Dictionary (Memory)
    # Starts as the full English sentences.
    shared_dictionary = WORLD_STATE.copy()
    accuracies = []
    
    for epoch, limit in enumerate(LIMITS):
        print(f"--- Epoch {epoch + 1}/{len(LIMITS)} | Bandwidth Limit: {limit} Tokens ---")
        
        # Pick a random concept to communicate
        target_concept = random.choice(list(WORLD_STATE.keys()))
        print(f"Target Concept : {target_concept} ({WORLD_STATE[target_concept][:30]}...)")
        
        # 1. Agent A Encodes
        dict_text = "\n".join([f"{k} is currently represented as: '{v}'" for k, v in shared_dictionary.items()])
        sys_a = (
            f"You are Agent A. You must transmit Concept {target_concept} to Agent B.\n"
            f"Here is your shared language dictionary so far:\n{dict_text}\n\n"
            f"You MUST compress the representation for {target_concept} to exactly {limit} tokens or fewer. "
            "You can use emojis or symbols. Keep the core semantic anchors. "
            "Output ONLY the new compressed code. No quotes or explanations."
        )
        code = call_llm(sys_a, "Generate the compressed code:")
        time.sleep(SLEEP_TIME)
        if not code:
            continue
            
        print(f"Agent A's Code : {code}")
        
        # 2. Agent B Decodes (Condition 1: Grounding)
        options_text = "\n".join([f"{k}: {v}" for k, v in WORLD_STATE.items()])
        sys_b = (
            f"You are Agent B. You received a code from Agent A.\n"
            f"Here is your shared language dictionary of past successes:\n{dict_text}\n\n"
            f"Which of the following 3 World State concepts does the code represent?\n{options_text}\n\n"
            "Output ONLY the exact ID (e.g. C1, C2, or C3)."
        )
        guess = call_llm(sys_b, f"Received Code: {code}")
        time.sleep(SLEEP_TIME)
        
        guessed_id = None
        for c in WORLD_STATE.keys():
            if c in guess:
                guessed_id = c
                break
                
        print(f"Agent B's Guess: {guessed_id}")
        
        # 3. Evaluate and Update State (Condition 3)
        if guessed_id == target_concept:
            print("Result         : SUCCESS ✅")
            shared_dictionary[target_concept] = code
            print(f"Dictionary updated for {target_concept} -> {code}\n")
            accuracies.append(1)
        else:
            print("Result         : FAILED ❌\n")
            accuracies.append(0)

    # Plot Accuracy
    plt.figure(figsize=(8, 5))
    cumulative_accuracy = [sum(accuracies[:i+1])/(i+1) for i in range(len(accuracies))]
    plt.plot(range(1, len(LIMITS) + 1), cumulative_accuracy, marker='o', color='green')
    plt.title("Alignment Accuracy with Grounding & Annealing")
    plt.xlabel("Epoch")
    plt.ylabel("Cumulative Accuracy")
    plt.grid(True)
    plt.savefig("grounded_accuracy.png")
    
    print("======================================================")
    print("FINAL ALIGNED MACHINE DICTIONARY (AT 5 TOKENS):")
    for k, v in shared_dictionary.items():
        print(f"{k}: {v}")
    print("======================================================")

if __name__ == "__main__":
    run_grounded_experiment()
