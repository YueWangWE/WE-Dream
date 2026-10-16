# Model and inference controls

WE-Dream uses a Wan2.1 I2V-14B video backbone with action/state projections and action/video flow-matching heads. The VAE, text encoder and image encoder are frozen during the released full-parameter DiT training recipes. Human pretraining uses either 32-D LAM actions, 48-D hand poses or action-free video supervision; G1 finetuning changes the state/action interface to 45/80 dimensions.

## Routed attention

`action_head_cfg.config.action_attend_video_ratio` controls the probability that action tokens attend to the noisy future video tokens during training:

| Value | Training route |
|---|---|
| `0.0` | Actions use observed history/state but not noisy future video |
| `1.0` | Actions can use noisy future video |
| `0.5` | Default: sample both routes |

The switch does not remove observed visual history or its cache. Video prediction and its loss remain active in both routes. Routes are sampled independently across distributed ranks. `action_free=true` is a different ablation: it removes action supervision.

## Action-only versus joint inference

The ordinary client sends `action_only_inference=true` with `--action-only`; omit it to jointly denoise video and actions. RTC always uses action-only and has no separate `--action-only` flag. Action-only still encodes observed images and uses history KV; it skips future-video denoising tokens. `--warmup-mode` only selects paths to compile before serving and does not change a client's request mode.

At 320×176, each video latent has 220 tokens. A generated block has 2 video latents + 24 actions + 1 state token: 465 joint tokens versus 25 action-only tokens, excluding observed-history encoding/cache. Action-only skips the unconditional-video CFG branch; action denoising uses the conditional prediction.

## Acceleration and quantization

| Control | Meaning |
|---|---|
| `NUM_DIT_STEPS=4` | Four DiT evaluations within the 16-step solver; evaluate at indices 0, 1, 7, 12 and reuse predictions on other updates |
| `NUM_DIT_STEPS=8` | Default ordinary inference evaluation schedule |
| `--fp8 --fp8-mode dynamic` | Blockwise DiT loading with FP8 weights and dynamic FP8 activations |
| `--fp8-text-encoder` | T5 linear weights in FP8 |
| `--fp8-token-embedding` | T5 embedding weights in per-row INT8 (despite the historical flag name) |
| `--fp8-kv-cache` | Self-attention KV stored in FP8 with scales; attention math remains BF16 |
| `RTC_STRIDE1=1` + client `--kv-scheme stride1` | Matching RTC observation/cache layout |

Cross-attention KV remains BF16. These switches cover different allocations and are all enabled in the 5090 recipe. BF16-only loading does not fit a 32 GB 5090. Joint inference has a larger activation footprint; use sufficient-memory hardware and compile its path explicitly when testing it.

Do not read `NUM_DIT_STEPS` as the number of solver updates. Use supported schedules; arbitrary values are not interpreted as arbitrary step counts. The old `--enable-dit-cache` flag is accepted for command compatibility but has no corresponding model reader; automatic history caching and the evaluation schedule above implement the active behavior.

## RTC

The released RTC recipe predicts a 24-action chunk, replans after 12 executed actions and supplies the prior chunk as a guided prefix. Defaults are `--execution-horizon 12`, `--inference-delay 10`, `--guidance-weight 5.0`, `--mask-schedule exponential`. Delay is measured in action ticks. The quantized path uses identity-Jacobian guidance rather than backpropagation through FP8 layers. Keep the client/server KV scheme aligned and tune delays against actual deployment latency.

See [Deployment](DEPLOYMENT.md) for paired commands and the runtime parameter tables. This guide describes the final configuration, not historical benchmark runs.
