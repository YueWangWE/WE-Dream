# Release review checklist

## Author decisions and checks

- [ ] Personally check **every training launcher parameter**, including backend, allocation, LR/warmup/decay, effective batch, data weights, frame/action sampling, shard settings, checkpoint initialization and save/resume behavior. Pretraining saves every 2,000 steps by agreement; G1 keeps its distinct 20k / 1e-5 / 0.05 / 1e-5 recipe.
- [ ] Check all server/client commands and parameter descriptions, including ordinary versus RTC mode, solver evaluations, quantization switches, cache scheme, guidance and delay.
- [ ] Confirm the G1-finetuned checkpoint and G1 processed-data download URLs and access terms. Include the public G1 SONIC processed example with videos, parquet episodes and GEAR metadata, and validate its documented reader and finetuning commands. Ensure the hand-data release uses the final per-source wrist corrections and Aria fingertip ordering.
- [ ] Package the four G1-finetuned models as exported safetensors with complete configuration/normalization metadata. Confirm the selected training steps and use portable component paths.
- [ ] Remove machine-specific source paths from the published G1 data copy. The inspected example has an absolute source path in `meta/merge_manifest.json` (`input_root`); this provenance field is not required for training.
- [x] All six ModelScope dataset READMEs and all four pretrained-model READMEs link to the [official repository](https://github.com/YueWangWE/WE-Dream). Dataset/weight contents and the download scripts' pinned revisions are unchanged.
- [ ] Confirm the final project license/NOTICE and complete upstream license inventory with the lab. The Apache-2.0 text for marked upstream files is included under `LICENSES/`; source copyright notices remain intact.
- [ ] Confirm whether any paper-only configurations should be published later. The public-data (`2kh`) scripts default to 4×8 GPUs as a configurable launch setting; the draft paper's G1 step count differs from the explicitly selected 20k script. The release scripts follow the selected code.
- [ ] Complete one training/resume/export cycle, ordinary/RTC open-loop runs and RTX 5090 startup on the final environment.

## Deployment-team checks

- [x] Complete the SONIC setup: [SONIC robot stack](SONIC.md) gives the repository, pinned commit, installation and model download. `encoder_client.py` is now bundled in `scripts/serve/`; `model_encoder.onnx` comes from `download_from_hf.py`.
- [x] Document G1 data collection in the [teleoperation guide](TELEOP.md): recording tools and commands, the LeRobot output of `run_data_exporter.py`, and how `action.motion_token` is recorded with the matching SONIC encoder; `convert_sonic_lerobot_to_we_dream.py` converts it.
- [x] Verify the final camera choice and multipart wire format. The SONIC `zed_server.py` replies `[rgb_jpeg, stereo_jpeg]` on 5558; the client pads missing parts and decodes only part 0, so the two-part reply works unchanged.
- [x] Verify neck state and command channels: the client reads measured `[yaw,pitch]` on 5560 and publishes commands on 5570. In the G1 training data, `state.neck` pitch has the opposite sign of `action.neck` pitch (per-episode correlation −0.96; yaw +0.90), matching the motor-frame 5560 stream, so no client sign flip is needed.
- [ ] Confirm Pico/SlimeVR action signs, radian units, state/action order, dataset time alignment and the motor-side sign settings. The paper's prose order “pitch/yaw” must not override code's serialized `[yaw,pitch]` order without checking.
- [ ] Check control-rate adaptation: the policy actions are 30 Hz; the downstream SONIC/WBC execution rate and interpolation are supplied by the deployment stack.
- [ ] Verify the real capture timestamps and frame rate of the selected G1 recordings. Historical notes mention a 15 Hz recording/playback mismatch; the current converter generates timestamps from `--fps` and does not resample recordings. Confirm that the released 30 Hz data actually has synchronized 30 Hz images, measured states and targets.

## Resolved during preparation

- EgoDex is the author-confirmed reference for the processed hand data. The documented EgoVerse wrist correction matrices match the source scripts; final representation, missing-hand zeros and position-outlier handling are defined in [Hand action](HAND_ACTION.md). The author also confirmed the local wrist-axis directions against processed EgoDex, MECKA, Aria and Scale examples.

- Use the final neck-enabled interface (45-D state, 80-D action).
- RTC always requests action-only; it needs no additional `--action-only` flag.
- RTC uses `stride1` at both ends, with server `RTC_STRIDE1=1`.
- The [SONIC robot stack](SONIC.md) startup and stop sequence was verified on the G1.
- Both G1 clients pad the 672×376 ZED frame with 8 black bottom rows to 672×384, matching the training data converter.
- The three LAM pipelines share adjacent-frame pairing, RGB crop/resize/normalization, checkpoint and encoder output; source readers and scheduling differ.
- Training acceleration patches are already connected to startup. FSDP2 enables compiled attention; ZeRO-3 does not.

## Validation performed during preparation

- Ten recipe/backend combinations compose successfully (five standalone launchers × two backends); the real training module's configuration preview loads.
- The five standalone training scripts preserve the recipe arguments, with one argument per line. Both backend configurations and a simulated Slurm spool-copy/self-launch pass. Runtime patch options use `training_patches`; compiler caches use a node-local `WE_DREAM_CACHE_DIR`.
- On H100s, the hand, latent-action and action-free scripts completed short FSDP2 training checks with finite loss and gradient norms, using real dataset samples and the default model/sampling settings.
- H100 hand pretraining passed a short ZeRO-3 training check. Compiled FSDP2 can run out of memory with limited GPU resources; see the backend guidance in [Pretraining](PRETRAIN.md).
- FSDP2 logs materialize the global gradient norm before printing it. Numerical checks confirm unchanged gradient clipping and consistent norm logging across processes.
- Hand-label checks confirm the six wrist correction matrices, zero-preserving rotations and EgoVerse head/device-frame, component-wise `>2.0 m` outlier rule. The current action transform retains zero-filled labels in the loss mask.
- All 11 model YAML class targets import under the renamed namespace; missing optional Transformer Engine falls back to FA2.
- CPU integration checks exercise synthetic G1 parquet/video/metadata alignment, episode shuffle/merge, LAM pair loading/encoding, RTC action-only requests and DCP export including normalization metadata.
- The 8-D `example_embodiment` passes CPU checks for GEAR conversion, the actual sharded reader and transforms, prompt routing, normalization/inverse normalization, relative-action block references, and a small instance of the production state/action projections with backward and optimizer steps. Full-model GPU finetuning on this embodiment remains unverified.
- Custom-data regression checks cover nonzero episode IDs after splitting, partial step filters, distinct anchor streams for a small corpus, conversion overwrite/path safeguards, state overflow rejection with zero-padding/masks preserved in training and evaluation, and single-file/sharded warm starts from 1-D/32-D to 8-D/8-D. The example's validator rejects short episodes and within-episode instruction changes unsupported by its inherited sampling contract.
- With the real `LAM_400k.ckpt`, the minimal example and original extraction wrapper produced identical float32 outputs on the same three input pairs (one each from EgoDex and EgoVerse 360p/480p). The documented example CLI also ran successfully on a real pair, using CPU.
- Re-extracted three adjacent pairs from one processed EgoDex episode: maximum absolute difference from stored labels was `2.66e-6`. Re-extracted three pairs each from processed EgoVerse 360p/480p MP4s: maximum differences were `0.167`/`0.267`. Their labels were extracted before lossy MP4 encoding; the original zarr path is unavailable for a comparison using the original frames, so exact label reproduction has not been verified for EgoVerse. These are small sample checks, not dataset-wide validation.
- The six processed EgoDex/EgoVerse datasets match their ModelScope releases across all 1,525,629 training files, including metadata, parquet and video contents. Repository renaming and layout cleanup preserve every payload hash. Downloads pin the verified revisions; real archive and loose-file downloads, extraction and resume checks pass. G1 format/reader validation remains a sample check.
- All four step-50,000 model releases match their selected safetensors sources byte for byte. The downloader passed real metadata downloads for every model and an uncached `2kh` latent weight-shard download; the remaining identical local shards passed cached-file SHA256 and index checks. All 16 dataset/checkpoint downloader tests pass.
- All four pretrained checkpoints pass a full load through the current model loader, including transforms and normalization metadata. Each loads all 2,146 tensors with no missing or unexpected keys; every loaded tensor matches its saved weights.
- The required Wan component files match the official upstream hashes. The tokenizer downloaded with the documented command loads successfully, and all four models load using these components at the documented paths.
- Ordinary/RTC client and open-loop help commands load; ordinary server help loads. Package wheel includes the YAML/ZeRO configuration files and excludes the local baseline.
- Public-source private-path/credential-pattern scan and documentation link checks pass.

> The independent release checkout contains no real datasets or model weights. Long training runs, a complete checkpoint save/resume/export cycle, real checkpoint replay, a fresh installation on RTX 5090 and robot operation remain to be validated. Short training checks do not establish convergence.
