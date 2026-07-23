import os
import time

# Note: This is a scaffold. You will need to pip install openai and provide an API key,
# or point the base_url to a local LLM like Ollama (http://localhost:11434/v1).
from openai import OpenAI

# Initialize client using Groq's OpenAI-compatible endpoint
client = OpenAI(
    api_key="YOUR_GROQ_API_KEY",
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "llama-3.1-8b-instant" # Fast, smart model available on Groq

def call_llm(system_prompt, user_prompt):
    """Helper function to call the LLM."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error connecting to LLM: {e}"

class Agent:
    def __init__(self, name):
        self.name = name

    def encode(self, concept, token_limit):
        """Agent A compresses the concept into a strict token/word limit."""
        system_prompt = (
            f"You are {self.name}. You must transmit the meaning of the given text to another agent. "
            f"However, you are under a severe bandwidth bottleneck. "
            f"You MUST compress the entire meaning into EXACTLY {token_limit} words or fewer. "
            "You can use symbols, emojis, abbreviations, or invent new slang. "
            "Do not output anything other than the compressed message."
        )
        return call_llm(system_prompt, concept)

    def decode(self, compressed_message):
        """Agent B reconstructs the original concept from the compressed message."""
        system_prompt = (
            f"You are {self.name}. You received a highly compressed message from another agent over a noisy channel. "
            "Your task is to decode this message and reconstruct the original, full-length concept it represents. "
            "Explain what you think the original detailed message was. Do not add conversational filler."
        )
        return call_llm(system_prompt, f"Compressed Message: {compressed_message}")

def evaluate_reconstruction(original, reconstructed):
    """An evaluator to score how well the meaning was preserved."""
    system_prompt = (
        "You are an impartial judge. Compare the Original Concept to the Reconstructed Concept. "
        "Score how well the core meaning was preserved on a scale of 1 to 10, where 10 is perfect preservation. "
        "Output ONLY the integer score."
    )
    user_prompt = f"Original: {original}\n\nReconstructed: {reconstructed}"
    score_str = call_llm(system_prompt, user_prompt)
    try:
        return int(score_str)
    except:
        return 0

def run_experiment():
    print("--- Starting Language Evolution Bottleneck Experiment ---")
    
    agent_a = Agent("Agent_A (Sender)")
    agent_b = Agent("Agent_B (Receiver)")
    
    original_concept = (
        "The red apple is located in the top right corner of the wooden table. "
        "Do not eat it, because it is poisoned."
    )
    print(f"\n[Original Concept]: {original_concept}")
    
    # We will slowly decrease the bandwidth (bottleneck) over epochs
    bandwidth_limits = [15, 10, 5, 3]
    
    for limit in bandwidth_limits:
        print(f"\n{'='*40}")
        print(f"Epoch with Bandwidth Limit: {limit} words")
        print(f"{'='*40}")
        
        # 1. Agent A encodes
        compressed_msg = agent_a.encode(original_concept, limit)
        print(f"\n[Agent A Output - Compressed Language]:\n{compressed_msg}")
        
        # 2. Agent B decodes
        reconstructed_msg = agent_b.decode(compressed_msg)
        print(f"\n[Agent B Output - Decoded Meaning]:\n{reconstructed_msg}")
        
        # 3. Evaluate
        score = evaluate_reconstruction(original_concept, reconstructed_msg)
        print(f"\n[Evaluation Score]: {score}/10")
        
        time.sleep(2) # Sleep to avoid rate limits

if __name__ == "__main__":
    run_experiment()
