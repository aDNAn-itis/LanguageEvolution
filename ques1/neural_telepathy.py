import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
NUM_CONCEPTS = 10
LATENT_DIM = 2 # The pure machine language will be exactly 2 floating point numbers
EPOCHS = 2000
LEARNING_RATE = 0.01

class AgentA_Encoder(nn.Module):
    """Translates a human concept into an alien machine vector."""
    def __init__(self):
        super(AgentA_Encoder, self).__init__()
        # Takes one-hot encoded concept -> Hidden -> 2D Latent Vector
        self.net = nn.Sequential(
            nn.Linear(NUM_CONCEPTS, 16),
            nn.ReLU(),
            nn.Linear(16, LATENT_DIM)
        )

    def forward(self, x):
        return self.net(x)

class AgentB_Decoder(nn.Module):
    """Translates an alien machine vector back into a human concept."""
    def __init__(self):
        super(AgentB_Decoder, self).__init__()
        # Takes 2D Latent Vector -> Hidden -> Concept Probabilities
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 16),
            nn.ReLU(),
            nn.Linear(16, NUM_CONCEPTS)
        )

    def forward(self, x):
        return self.net(x)

def train_and_extract_language(noise_level, title):
    print(f"\n--- Training Generative EmCom with Noise Level: {noise_level} ---")
    
    agent_a = AgentA_Encoder()
    agent_b = AgentB_Decoder()
    
    optimizer = optim.Adam(list(agent_a.parameters()) + list(agent_b.parameters()), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # The dataset: just the 10 concepts
    concepts = torch.eye(NUM_CONCEPTS)
    labels = torch.arange(NUM_CONCEPTS)

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        
        # 1. Agent A encodes concepts into Machine Language (Vectors)
        machine_vectors = agent_a(concepts)
        
        # 2. Shannon's Channel (Injecting Gaussian Noise)
        noise = torch.randn_like(machine_vectors) * noise_level
        noisy_vectors = machine_vectors + noise
        
        # 3. Agent B decodes the noisy vectors
        predictions = agent_b(noisy_vectors)
        
        # 4. Compute Loss & Backpropagate
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            acc = (predictions.argmax(dim=1) == labels).float().mean().item()
            print(f"Epoch {epoch} | Loss: {loss.item():.4f} | Accuracy: {acc * 100:.1f}%")

    # Extract the final "Dictionary" (The fixed coordinates in Latent Space)
    with torch.no_grad():
        final_vectors = agent_a(concepts).numpy()
    
    return final_vectors

def plot_latent_spaces(vectors_clean, vectors_noisy):
    plt.figure(figsize=(12, 6))

    # Clean Channel Plot
    plt.subplot(1, 2, 1)
    plt.title("Zipf's Law (No Noise)\nVectors are tightly clustered to save energy")
    plt.scatter(vectors_clean[:, 0], vectors_clean[:, 1], color='blue', s=100)
    for i in range(NUM_CONCEPTS):
        plt.annotate(f"Concept {i}", (vectors_clean[i, 0], vectors_clean[i, 1]), xytext=(5, 5), textcoords='offset points')
    plt.grid(True)
    plt.axis('equal')

    # Noisy Channel Plot
    plt.subplot(1, 2, 2)
    plt.title("Shannon's Law (High Noise)\nVectors repel each other to create Redundancy margins")
    plt.scatter(vectors_noisy[:, 0], vectors_noisy[:, 1], color='red', s=100)
    for i in range(NUM_CONCEPTS):
        plt.annotate(f"Concept {i}", (vectors_noisy[i, 0], vectors_noisy[i, 1]), xytext=(5, 5), textcoords='offset points')
    plt.grid(True)
    plt.axis('equal')

    plt.tight_layout()
    plt.savefig("true_machine_language.png")
    print("\nSaved latent space visualization to true_machine_language.png")

if __name__ == "__main__":
    print("======================================================")
    print("EXPERIMENT 5: NEURAL TELEPATHY & TRUE MACHINE LANGUAGE")
    print("======================================================")
    
    # Run with almost no noise (Zipfian compression)
    clean_language = train_and_extract_language(noise_level=0.01, title="Clean")
    
    # Run with high noise (Shannon's structural redundancy)
    noisy_language = train_and_extract_language(noise_level=0.5, title="Noisy")
    
    plot_latent_spaces(clean_language, noisy_language)
    
    print("\n======================================================")
    print("FINAL MACHINE DICTIONARY (VECTOR COORDINATES FOR CONCEPT 0):")
    print(f"Zipf's Vector (Clean) : [{clean_language[0][0]:.4f}, {clean_language[0][1]:.4f}]")
    print(f"Shannon's Vector (Noisy): [{noisy_language[0][0]:.4f}, {noisy_language[0][1]:.4f}]")
    print("======================================================")
