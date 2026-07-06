# Historical resource-allocation detail omitted.
#     scripts/serve/g1_sonic_server.py \
#     --port 5000 \
#     --enable-dit-cache \
#     --include-neck \
#     --model-path ./checkpoints/dz_g1sonic_0422_latentpretrain/checkpoint-6000 \
#     --warmup-mode action_only \
#     --fp8 \
#     --fp8-mode dynamic \
#     --fp8-text-encoder \
#     --fp8-token-embedding \
#     --fp8-kv-cache

### RTC版 (RTX 5090 / Blackwell sm_120)
# 环境：conda env dreamzero_bw (torch 2.11.0+cu128 + triton 3.6 + FA2 + fp8)。
#   conda activate dreamzero_bw   # 运行前先激活
# 5090 三个必须项（缺一个 warmup 就 SIGSEGV，详见 docs/RTC_5090_BLACKWELL_SIGSEGV.md）：
#   1) triton sm_120a 补丁 -> wan_flow_matching_action_tf._patch_triton_sm120()（import 时自动打，无需手动）
#   2) 大栈规避 inductor sympy 深递归 -> 下面的 ulimit -s
#   3) 已移除 server 里临时的 faulthandler(90s) 看门狗
# TORCHINDUCTOR_CACHE_DIR：持久化编译缓存，二次启动 warmup 大幅加速（首次冷编译 ~40min）。

ulimit -s 1048576                                   # 1GB 栈：inductor 符号形状深递归需要
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/dreamzero/inductor

CUDA_VISIBLE_DEVICES=0 NUM_DIT_STEPS=4 RTC_STRIDE1=1 PYTHONPATH=. \
# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server_rtc.py \
    --port 5000 --host 127.0.0.1 --enable-dit-cache --include-neck \
    --model-path ./checkpoints/dz_g1sonic_0422_latentpretrain/checkpoint-6000 \
    --warmup-mode action_only \
    --fp8 --fp8-mode dynamic --fp8-text-encoder --fp8-token-embedding --fp8-kv-cache