import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. MODERN COMPONENTS: RMSNORM & ROTARY EMBEDDINGS (ROPE)
# =====================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama/Gemma style models)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) for relative position awareness."""
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        # dim should be head_dim
        self.dim = dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        # [max_seq_len, dim // 2] -> [max_seq_len, dim]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :self.dim // 2]
        x2 = x[..., self.dim // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        # x shape: [batch, heads, seq_len, head_dim]
        return self.cos_cached[:seq_len, :], self.sin_cached[:seq_len, :]

    def apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # cos, sin shape: [seq_len, head_dim] -> unsqueeze to match batch and heads
        cos = cos.unsqueeze(0).unsqueeze(1) # [1, 1, seq_len, head_dim]
        sin = sin.unsqueeze(0).unsqueeze(1)
        return (x * cos) + (self._rotate_half(x) * sin)

# =====================================================================
# 2. CORE ATTENTION & FEED-FORWARD (SWIGLU)
# =====================================================================

class ModernCausalAttention(nn.Module):
    """Multi-Head Attention featuring RoPE and Causal Masking."""
    def __init__(self, embed_dim: int, n_heads: int, rope: RotaryEmbedding):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.rope = rope
        
        assert self.head_dim * n_heads == embed_dim, "embed_dim must be divisible by n_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, C = x.shape
        
        # Project and reshape to [B, n_heads, S, head_dim]
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE positional tracking
        cos, sin = self.rope(q, S)
        q = self.rope.apply_rope(q, cos, sin)
        k = self.rope.apply_rope(k, cos, sin)
        
        # Scaled dot-product causal attention
        # Using PyTorch's optimized scaled_dot_product_attention if available, 
        # or standard manual calculation with a causal mask.
        attn_mask = torch.ones(S, S, device=x.device, dtype=torch.bool).tril(diagonal=0)
        
        # Efficient FlashAttention or math fallback automatically handled via SDPA
        out = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=attn_mask.unsqueeze(0).unsqueeze(1), # Broadcast over B and heads
            dropout_p=0.0 if self.training else 0.0,
            is_causal=False # Explicitly passed the mask matrix instead
        )
        
        # Reshape back to [B, S, C]
        out = out.transpose(1, 2).contiguous().view(B, S, C)
        return self.out_proj(out)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU Activation Feed-Forward Network (Gated Linear Unit)."""
    def __init__(self, embed_dim: int, intermediate_dim: int):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, intermediate_dim, bias=False)
        self.w2 = nn.Linear(embed_dim, intermediate_dim, bias=False)
        self.w3 = nn.Linear(intermediate_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Swish(x * W1) * (x * W2) -> Project back via W3
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

# =====================================================================
# 3. FULL TRANSFORMER BLOCK & DECODER-ONLY MODEL
# =====================================================================

class TransformerDecoderBlock(nn.Module):
    """Pre-LN Block with Attention and SwiGLU FeedForward."""
    def __init__(self, embed_dim: int, n_heads: int, intermediate_dim: int, rope: RotaryEmbedding):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.attn = ModernCausalAttention(embed_dim, n_heads, rope)
        
        self.ffn_norm = RMSNorm(embed_dim)
        self.ffn = SwiGLUFeedForward(embed_dim, intermediate_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection over Causal Attention
        x = x + self.attn(self.attn_norm(x))
        # Residual connection over Feed Forward Block
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CustomTransformerLanguageModel(nn.Module):
    """The Complete Decoder-Only Transformer Architecture from scratch."""
    def __init__(self, vocab_size: int, embed_dim: int, n_layers: int, n_heads: int, max_seq_len: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.rope = RotaryEmbedding(dim=embed_dim // n_heads, max_seq_len=max_seq_len)
        
        # Calculate a typical hidden hidden expansion for SwiGLU (often ~2/3 of standard 4x hidden)
        intermediate_dim = int(2 * (embed_dim * 4) / 3)
        
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(embed_dim, n_heads, intermediate_dim, self.rope)
            for _ in range(n_layers)
        ])
        
        self.final_norm = RMSNorm(embed_dim)
        self.output_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Weight tying (Optional but highly recommended practice)
        self.token_embedding.weight = self.output_head.weight

    def forward(self, token_ids: torch.Tensor, targets: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.token_embedding(token_ids)
        
        for layer in self.layers:
            x = layer(x)
            
        x = self.final_norm(x)
        logits = self.output_head(x)
        
        loss = None
        if targets is not None:
            # Shift targets and logits for causal autoregressive next-token alignment
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_targets.view(-1))
            
        return logits, loss

# =====================================================================
# 4. EXECUTION LOOP (TEST TRAIN SCRIPT)
# =====================================================================

if __name__ == "__main__":
    # Hyperparameters
    VOCAB_SIZE = 5000
    EMBED_DIM = 256
    N_LAYERS = 4
    N_HEADS = 8
    MAX_SEQ_LEN = 128
    BATCH_SIZE = 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing model pipeline using hardware back-end: {device}")

    # Initialize model
    model = CustomTransformerLanguageModel(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        max_seq_len=MAX_SEQ_LEN
    ).to(device)

    # Simple optimization configuration
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # Generate mock inputs (random token IDs)
    mock_input_tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, MAX_SEQ_LEN), device=device)
    # Autoregressive generation implies standard training pairs targets == input tokens
    mock_target_tokens = mock_input_tokens.clone()

    # Step through a singular standard optimization training iteration
    model.train()
    optimizer.zero_grad()
    
    logits, loss = model(mock_input_tokens, mock_target_tokens)
    
    loss.backward()
    optimizer.step()
    
    print("\n--- Model Summary ---")
    print(f"Logits output matrix dimensions: {list(logits.shape)}")
    print(f"Initial Computed Training Loss  : {loss.item():.4f}")
    print("Transformer compilation and backward step pass successful!")