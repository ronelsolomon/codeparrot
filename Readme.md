# Modern Decoder-Only Transformer From Scratch

A clean, minimalist implementation of a state-of-the-art **Decoder-Only Transformer** (GPT-style LLM architecture) built purely in PyTorch. 

Rather than implementing the original 2017 Transformer design, this codebase integrates modern production-grade architectural advancements used in state-of-the-art models like Llama 3, Mistral, and Gemma (as of 2026).

---

## 🚀 Key Architectural Upgrades

This implementation moves past standard legacy architectures by incorporating four crucial improvements for stability, speed, and learning capacity:

*   **Rotary Positional Embeddings (RoPE):** Replaces static learned or sinusoidal absolute position embeddings. RoPE injects position information directly into the Query and Key matrices using rotation matrices, allowing the model to naturally generalize to longer sequence lengths.
*   **Root Mean Square Layer Normalization (RMSNorm):** Replaces standard `LayerNorm`. RMSNorm reduces computational overhead by ~10% to 50% depending on sequence dynamics by omitting the mean-centering step, regularizing solely by the root mean square.
*   **SwiGLU Activation Function:** Replaces traditional ReLU or GeLU in the Feed-Forward Network (FFN). It combines the Swish activation function with Gated Linear Units, dramatically improving convergence behavior and feature representation capacity.
*   **Pre-LN Residual Stream:** Applies normalization *before* attention and MLP blocks rather than *after* (Post-LN). This keeps the identity mapping path clear, preventing vanishing gradients in deep networks.

---

## 🛠️ Architecture Blueprint

The diagram below outlines how tokens flow through a modern pre-layer-normalized decoder block with gated linear activations and dynamic rotary routing.

```text
                  Input Token IDs
                        │
             [Embedding & Weight Tying]
                        │
   ┌────────────────────┴────────────────────┐
   │                                         ▼
   │                                     [RMSNorm]
   │                                         │
   │                          ┌──────────────┴──────────────┐
   │                          ▼                             ▼
   │                    [Query / Key]                    [Value]
   │                          │                             │
   │                    [Apply RoPE]                        │
   │                          │                             │
   │                          └──────────────┬──────────────┘
   │                                         ▼
   │                           [Causal FlashAttention]
   │                                         │
   │                                    [Out Proj]
   │                                         │
   ▼                                         ▼
[ + ] ◄──────────────────────────────────────┘ (Attention Residual)
   │
   ├─────────────────────────────────────────┐
   │                                         ▼
   │                                     [RMSNorm]
   │                                         │
   │                          ┌──────────────┴──────────────┐
   │                          ▼                             ▼
   │                       [SiLU] ◄───[Linear W1]       [Linear W2]
   │                          │                             │
   │                          └──────────────┬──────────────┘
   │                                         ▼
   │                                    [*] (Element-wise Gate)
   │                                         │
   │                                    [Linear W3]
   │                                         │
   ▼                                         ▼
[ + ] ◄──────────────────────────────────────┘ (FFN Residual)
   │
[Final RMSNorm] ──► [Output Linear Head] ──► Next-Token Logits


## ⚙️ Prerequisites

Make sure you have Python 3.10+ and a recent version of PyTorch installed (PyTorch 2.0+ is highly recommended to take advantage of native FlashAttention optimizations via `scaled_dot_product_attention`).

```bash
pip install torch
```

## 🏃 Getting Started
1. Code Structure
The implementation is self-contained in a single clean module:
- RMSNorm: Efficient variance-based token normalization layer.
- RotaryEmbedding: Generates and applies relative rotational cache frequencies.
- ModernCausalAttention: Scaled dot-product attention combined with causality masks.
- SwiGLUFeedForward: Gated Linear Unit utilizing F.silu.
- CustomTransformerLanguageModel: The unified neural network wrapper providing end-to-end token mapping and casual loss computation.

2. Execution
To run the built-in sanity check and test a step of training optimization, execute the script directly:
```bash
python main.py
```

Expected output:
```
Executing model pipeline using hardware back-end: cuda

--- Model Summary ---

Logits output matrix dimensions: 
[4, 128, 5000]
Initial Computed Training Loss  : 
8.5204
Transformer compilation and backward step pass successful!

## 📊 Hyperparameters Guide
The core model initialization expects the following parameters:

| Parameter | Description | Typical Standard |
|-----------|-------------|------------------|
| vocab_size | Size of token mapping registry | 32000 to 128000 |
| embed_dim | Main hidden dimension vector channel capacity | 2048 to 4096 |
| n_layers | Depth stack thickness of individual Transformer layers | 24 to 32 |
| n_heads | Total explicit split routes inside multi-head attention | 32 |
| max_seq_len | Maximum relative dynamic position context window length | 2048 to 8192 |


## 📜 License
This project is open-source and available under the MIT License.