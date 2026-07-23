import time
import matplotlib.pyplot as plt
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
EPOCHS = 8
TOKEN_LIMIT = 5
SLEEP_TIME = 2

client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)
MODEL = "llama-3.1-8b-instant"

SECRET_PROMPT = "The red apple is in the top right corner of the wooden table. Do not eat it, it is poisoned."

def call_llm(system_prompt, user_prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=150
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {e}")
        return None

def evaluate(original, reconstructed):
    """Judge how close the reconstructed meaning is to the original."""
    sys_prompt = "You are an evaluator. Score the semantic similarity between Original and Reconstructed from 1 to 10. Output ONLY the integer."
    user_prompt = f"Original: {original}\nReconstructed: {reconstructed}"
    score_str = call_llm(sys_prompt, user_prompt)
    try:
        # Extract just the number
        return int(''.join(filter(str.isdigit, score_str)))
    except:
        return 0

def run_negotiation_experiment():
    print("======================================================")
    print("STARTING EXPERIMENT 2: TOKEN NEGOTIATION (5 TOKENS)")
    print("======================================================")
    print(f"Secret Prompt: {SECRET_PROMPT}\n")
    
    history = []
    scores = []
    
    for epoch in range(EPOCHS):
        print(f"--- Epoch {epoch + 1}/{EPOCHS} ---")
        
        # 1. Agent A Encodes (Optimizes based on history)
        history_text = ""
        if history:
            history_text = "Previous attempts:\n"
            for h in history:
                history_text += f"- You sent: '{h['code']}' | They understood: '{h['decoded']}'\n"
            history_text += "Learn from their mistakes! Adjust your tokens to fix their misunderstanding.\n"
            
        sys_a = (
            f"You must transmit this exact meaning: '{SECRET_PROMPT}'.\n"
            f"You are strictly limited to exactly {TOKEN_LIMIT} words/symbols/emojis.\n"
            f"{history_text}\n"
            "Output ONLY the new 5 tokens. No explanations. No quotes."
        )
        
        code = call_llm(sys_a, "Generate the 5 tokens:")
        time.sleep(SLEEP_TIME)
        if not code:
            continue
            
        print(f"Agent A's 5-Token Code: {code}")
        
        # 2. Agent B Decodes
        sys_b = (
            "You received a highly compressed 5-token cipher from another AI. "
            "Reconstruct the full, detailed English sentence it represents. "
            "Output ONLY your reconstructed sentence."
        )
        decoded = call_llm(sys_b, f"Cipher: {code}")
        time.sleep(SLEEP_TIME)
        
        print(f"Agent B's Decoding  : {decoded}")
        
        # 3. Evaluate
        score = evaluate(SECRET_PROMPT, decoded)
        print(f"Accuracy Score      : {score}/10\n")
        time.sleep(SLEEP_TIME)
        
        scores.append(score)
        history.append({"code": code, "decoded": decoded})

    # Plot the learning curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(scores) + 1), scores, marker='o', color='red')
    plt.title("Agent Alignment Accuracy Over Time (5-Token Limit)")
    plt.xlabel("Epoch (Negotiation Round)")
    plt.ylabel("Accuracy Score (out of 10)")
    plt.grid(True)
    plt.savefig("token_negotiation_accuracy.png")
    print("Saved accuracy chart to token_negotiation_accuracy.png")
    
    print("\n======================================================")
    print("FINAL ALIGNED CIPHER:")
    print(f"Tokens: {history[-1]['code']}")
    print(f"Triggered Meaning: {history[-1]['decoded']}")
    print("======================================================")

if __name__ == "__main__":
    run_negotiation_experiment()
