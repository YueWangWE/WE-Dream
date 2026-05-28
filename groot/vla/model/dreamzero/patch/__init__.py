"""
RLinf-derived runtime patches for DreamZero training acceleration.

Patches applied at training startup via apply_training_patches():
1. VAE batch encoding (process entire batch instead of per-sample loop)
2. torch.compile on CausalWanSelfAttention sub-methods
3. Gradient checkpointing fix for use_reentrant=True with batch > 1
4. torch._dynamo config tuning
"""
