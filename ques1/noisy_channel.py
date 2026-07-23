import time
import random
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
EPOCHS = 6
NOISE_RATE = 0.40 # 40% of characters will be destroyed in transit
SLEEP_TIME = 2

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

# We start with the hyper-compressed Zipfian dictionary from Experiment 3
shared_dictionary = {
    "C1": "🍎🔴⬆️⚠️",
    "C2": "🔑⬆️🔓💡",
    "C3": "🚪⚠️🔓"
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
            max_tokens=100
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API Error: {e}")
        return None

def apply_shannon_noise(message):
    """Simulates acoustic noise by randomly dropping characters."""
    noisy_message = ""
    for char in message:
        if char == " ":
            noisy_message += " "
        elif random.random() < NOISE_RATE:
            noisy_message += "🔲" # Represents a dropped/corrupted packet
        else:
            noisy_message += char
    return noisy_message

def run_noisy_experiment():
    print("======================================================")
    print("STARTING EXPERIMENT 4: SHANNON'S NOISY CHANNEL")
    print("======================================================\n")
    print(f"Noise Rate: {NOISE_RATE*100}%\n")
    
    for epoch in range(EPOCHS):
        print(f"--- Epoch {epoch + 1}/{EPOCHS} ---")
        
        target_concept = random.choice(list(WORLD_STATE.keys()))
        print(f"Target Concept : {target_concept} ({WORLD_STATE[target_concept]})")
        
        # 1. Agent A Encodes (Adding Redundancy)
        current_code = shared_dictionary[target_concept]
        sys_a = (
            f"You are Agent A transmitting over a highly corrupted channel where 40% of the signal is destroyed.\n"
            f"Your base code for Concept {target_concept} is: '{current_code}'\n\n"
            "If you send this short code, it will be destroyed. You must add REDUNDANCY to the code to ensure it survives. "
            "Repeat characters, add synonyms, or pad the code with safety markers.\n"
            "Output ONLY the new, redundant code. Do not use quotes or explanations."
        )
        redundant_code = call_llm(sys_a, "Generate the redundant code:")
        time.sleep(SLEEP_TIME)
        
        if not redundant_code:
            continue
            
        print(f"Agent A Sends  : {redundant_code}")
        
        # 2. THE NOISY CHANNEL
        corrupted_code = apply_shannon_noise(redundant_code)
        print(f"Noise Applies! : {corrupted_code}")
        
        # 3. Agent B Decodes
        options_text = "\n".join([f"{k}: {v}" for k, v in WORLD_STATE.items()])
        sys_b = (
            f"You are Agent B. You received a heavily corrupted code over a noisy channel.\n"
            f"Which of these 3 concepts does the surviving signal represent?\n{options_text}\n\n"
            "Output ONLY the exact ID (e.g. C1, C2, or C3)."
        )
        guess = call_llm(sys_b, f"Corrupted Signal: {corrupted_code}")
        time.sleep(SLEEP_TIME)
        
        guessed_id = None
        for c in WORLD_STATE.keys():
            if c in guess:
                guessed_id = c
                break
                
        print(f"Agent B's Guess: {guessed_id}")
        
        # 4. Update Dictionary
        if guessed_id == target_concept:
            print("Result         : SUCCESS ✅ (Redundancy saved the message!)")
            shared_dictionary[target_concept] = redundant_code
            print(f"Dictionary updated to the new redundant form.\n")
        else:
            print("Result         : FAILED ❌ (Code destroyed by noise)\n")

    print("======================================================")
    print("FINAL MACHINE DICTIONARY (AFTER NOISE ADAPTATION):")
    for k, v in shared_dictionary.items():
        print(f"{k}: {v}")
    print("======================================================")

if __name__ == "__main__":
    run_noisy_experiment()
