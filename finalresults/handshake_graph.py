import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================
LATENT_DIM = 2      # Using 2D so we can graph it beautifully
NUM_CONCEPTS = 8    # Total concepts

# Set seed for reproducibility
np.random.seed(42)

# 1. The "True" Concepts in the Universe
universal_concepts = np.random.rand(NUM_CONCEPTS, LATENT_DIM) * 10

# 2. Simulate the Brains (Different Neural Architectures)
# OpenAI's brain rotates and scales the true concepts
theta_a = np.radians(45)
matrix_openai = np.array([[np.cos(theta_a), -np.sin(theta_a)], 
                          [np.sin(theta_a),  np.cos(theta_a)]]) * 1.5

# Google's brain rotates and scales differently
theta_b = np.radians(-30)
matrix_google = np.array([[np.cos(theta_b), -np.sin(theta_b)], 
                          [np.sin(theta_b),  np.cos(theta_b)]]) * 0.8

brain_openai = np.dot(universal_concepts, matrix_openai)
brain_google = np.dot(universal_concepts, matrix_google)

# 3. The Mathematical Handshake (Least Squares Alignment)
# They share only the first 3 points as anchors
NUM_ANCHORS = 3
anchors_openai = brain_openai[:NUM_ANCHORS]
anchors_google = brain_google[:NUM_ANCHORS]

# Formula: W = (A^T * A)^-1 * A^T * B
A = anchors_openai
B = anchors_google
transformation_matrix = np.linalg.inv(A.T.dot(A)).dot(A.T).dot(B)

# Translate ALL OpenAI concepts using the calculated matrix
translated_openai = np.dot(brain_openai, transformation_matrix)

# ==========================================
# GENERATE VISUAL GRAPHS
# ==========================================
plt.figure(figsize=(14, 6))

# Subplot 1: PRE-HANDSHAKE (Misaligned)
plt.subplot(1, 2, 1)
plt.title("Phase 1: Pre-Handshake (Total Misalignment)")
plt.scatter(brain_openai[:, 0], brain_openai[:, 1], color='red', label="OpenAI's Brain (Unseen)", marker='o', s=100)
plt.scatter(brain_google[:, 0], brain_google[:, 1], color='blue', label="Google's Brain (Native)", marker='s', s=100)
for i in range(NUM_CONCEPTS):
    plt.annotate(f"C{i+1}", (brain_openai[i, 0], brain_openai[i, 1]), color='red')
    plt.annotate(f"C{i+1}", (brain_google[i, 0], brain_google[i, 1]), color='blue')
plt.grid(True)
plt.legend()
plt.axis('equal')

# Subplot 2: POST-HANDSHAKE (Aligned)
plt.subplot(1, 2, 2)
plt.title("Phase 2: Post-Handshake (Perfect Telepathy)")
# We plot the translated OpenAI points (they should perfectly overlap Google's points)
plt.scatter(translated_openai[:, 0], translated_openai[:, 1], color='purple', label="Translated OpenAI (Matches Google)", marker='*', s=200, zorder=2)
plt.scatter(brain_google[:, 0], brain_google[:, 1], color='blue', label="Google's Brain", marker='s', s=100, zorder=1)

for i in range(NUM_CONCEPTS):
    plt.annotate(f"C{i+1}", (brain_google[i, 0], brain_google[i, 1]), color='black')

plt.grid(True)
plt.legend()
plt.axis('equal')

plt.tight_layout()
plt.savefig("/home/adnan/Desktop/Sakana_ai/finalresults/latent_handshake.png")
print("Saved visualization to /home/adnan/Desktop/Sakana_ai/finalresults/latent_handshake.png")
