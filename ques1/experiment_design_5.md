# Experiment Design 5: Neural Telepathy & Generative EmCom

## Objective
To address the critique that previous experiments evolved *human emojis* rather than true *machine language*. We will implement a deep learning Encoder-Decoder architecture based on the **Generative Emergent Communication (Generative EmCom)** framework (Taniguchi et al., Kouwenhoven et al.). 

This experiment forces two neural networks to invent a true alien machine language consisting entirely of continuous, high-dimensional floating-point vectors (Latent Space Embeddings).

## Theoretical Foundation
1. **The Collective World Model:** Humans encoded reality into English. In this simulation, Agent A (The Encoder) overwrites English and encodes reality into raw mathematical vectors.
2. **Zipf's Information Bottleneck:** We restrict the bandwidth. Agent A must compress a 10-dimensional concept into a tiny 2-dimensional vector.
3. **Shannon's Noisy Channel:** We inject Gaussian noise into the transmission vector. To survive the noise, the AIs must learn to push their vectors far apart in the mathematical space (creating "Redundancy" via spatial margins).

## The Deep Learning Architecture
We will use PyTorch to build a Multi-Agent Reinforcement Learning (MARL) Autoencoder setup.
- **Agent A (Sender):** A neural network that takes a concept ID (one-hot vector) and outputs a 2D continuous vector (The Machine Word).
- **The Channel:** We add random Gaussian noise to the vector.
- **Agent B (Receiver):** A neural network that receives the noisy 2D vector and must classify which of the 10 original concepts it represents.

## What We Are Measuring
By setting the Machine Language to exactly 2 Dimensions, we can literally plot the language on an X/Y scatter graph. We will see exactly how the AI organizes meaning in its brain. 
- Without noise, the vectors will be clustered tightly.
- With noise, we will see the vectors repel each other to ensure the "telepathy" doesn't get confused (a visual proof of Shannon's Information Theory).
