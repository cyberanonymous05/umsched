"""Mechanism check (CPU, tiny random Phi-4-mini-shaped model): chunked prefill with a DynamicCache vs one full forward
over 8192 tokens, stock transformers LongRoPE switching vs long factors forced for the whole window."""
import sys, torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
cfg = AutoConfig.from_pretrained(sys.argv[1])
cfg.num_hidden_layers = 2; cfg.hidden_size = 256; cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1
cfg.head_dim = 128; cfg.intermediate_size = 128; cfg.vocab_size = 4096; cfg.pad_token_id = 0
torch.manual_seed(0)
m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa").eval()
rot = m.model.rotary_emb
print("rope", cfg.rope_parameters.get("rope_type"), "orig_max", cfg.rope_parameters.get("original_max_position_embeddings"))
N, STEP = 8192, 2048
ids = torch.randint(1, 4096, (1, N))
with torch.no_grad():
    full = m(input_ids=ids).logits[0, -STEP:]
    def chunked():
        c = DynamicCache(config=cfg); out = None
        for s in range(0, N, STEP):
            out = m(input_ids=ids[:, s:s + STEP], past_key_values=c, use_cache=True).logits[0]
        return out
    stock = chunked()
    short = rot.original_inv_freq.clone()
    long_f, _ = ROPE_INIT_FUNCTIONS["longrope"](cfg, "cpu", seq_len=cfg.rope_parameters["original_max_position_embeddings"] + 1)
    rot.original_inv_freq = long_f            # force long factors for every chunk of an 8K window
    forced = chunked()
    rot.original_inv_freq = short
print("max|chunked_stock - full| =", (stock - full).abs().max().item())
print("max|chunked_forced_long - full| =", (forced - full).abs().max().item())
