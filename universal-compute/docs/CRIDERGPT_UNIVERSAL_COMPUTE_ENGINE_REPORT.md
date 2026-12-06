# CriderGPT Universal Compute Engine 1.0

## Implemented and tested

The first working stage runs in the repository and in an isolated Ubuntu checkout at `/opt/cridergpt/compute-stage`. The Python CLI exposes hardware inventory, backend selection, numerical benchmarking, an isolated Vulkan build, a persistent local diagnostics queue, and the existing image trainer's dry-run plan. Vulkan execution uses a native C++ adapter and GLSL compute kernels. The backends share a verification contract. CPU reference and Radeon Vulkan were exercised. PyTorch CUDA, ROCm and Intel XPU adapter code is present, with no hardware verification. OpenCL has no execution adapter.

The Vulkan benchmark allocates a coherent storage buffer, uploads initial tensors once, dispatches vector addition and multiplication, 8×8 shared-memory tiles for a 16×16 matrix product, a parallel two-layer ReLU network forward and explicit backward pass, and gradient averaging plus SGD. Intermediate tensors stay in the storage buffer through four dispatches. The fence bounds waits, and the host compares output to scalar CPU calculations and central finite differences. Vulkan gradients are explicitly implemented for this fixture. A general automatic differentiation compiler is pending.

## Hardware and measurements

The Ubuntu server reported an AMD Radeon RX 580 2048SP, PCI `1002:6fdf`, dedicated VRAM 8 GiB, Mesa RADV Polaris10, and Vulkan API 1.4.318. It was verified with the hardware ICD and physically identified as a discrete GPU. Mesa was 25.2.8 and kernel driver amdgpu. The PVE host reported a Ryzen 7 5700G with 8 physical cores, 16 threads and Cezanne Vega graphics with 512 MiB reported dedicated allocation. A CPU reference test passed there. No Vega Vulkan execution was verified. Intel Arc B570 and RTX 3060 were absent from the tested hosts. No capability is inferred from product names.

| Measurement | Actual result |
|---|---:|
| RX 580 fixture repeats | 5 passed |
| RX 580 median submit-to-fence time | 0.361 ms |
| RX 580 median process wall time | 26.55 ms |
| CPU reference median wall time (3 repeats) | 0.341 ms |
| Maximum RX 580 parameter-update error | 2.38 × 10^-8 |
| Maximum RX 580 finite-difference gradient error | 5.01 × 10^-10 |
| Mean half-squared fixture loss | 0.07778549 → 0.05523714 |

The fixture is intentionally tiny. Wall time includes GPU process initialization and shows why dispatching small workloads may be slower than keeping them on CPU. These timings do not establish sustained throughput, memory bandwidth, VRAM peak, or comparative training speed. Temperature was sampled near 50°C at the GPU. Power and transfer bandwidth were not measured.

## Operator workflow and protection

- `./crider-compute detect` reads Linux DRM, PCI, sysfs sensors, RAM, disk, CPU and available Vulkan discovery. Missing readings remain null. GTT is reported as an aperture reading, not dedicated VRAM.
- `./crider-compute install-backend --profile diagnostics --build --toolchain /opt/cridergpt/rx580-pilot/toolchain` builds with isolated headers and shader tools using the host compiler. No host driver or kernel installation is performed. The interactive profiles currently select setup intent only.
- `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json ./crider-compute benchmark --backend vulkan` runs the bounded fixture. CPU fallback is explicit.
- `./crider-compute jobs --enqueue vulkan` enqueues a fixed benchmark; `./crider-compute worker start` processes one job with a one-worker lock and a recognized CPU/GPU temperature gate. A staging run refused ambiguous motherboard sensor readings; the gate was corrected to use CPU/GPU sensor drivers and the next queued run passed. The watcher is not continuous and these diagnostics remain manually invoked.
- `./crider-compute status` prints hardware and the bounded recent queue capability results. Training Control can expose the snapshot to authenticated operators through the staged `/v1/training/compute` handler. There is no installed dashboard widget or remote dispatch service.
- `./crider-compute train image <dataset> <run> --scripts <pinned-trainer-directory>` passes approved dataset validation and argument construction to the existing image training planner. It never launches training. Synthetic dry-run verification passed.

## Files and licensing

New source is under `cridergpt-compute/`, primarily `crider-compute`, `hardware/linux.py`, `backends/providers.py`, `backends/vulkan/`, `benchmarks/reference.py`, `workers/queue.py`, and tests. Staged Training Control changes are in `training-control/admin_api.py` and its tests. Existing production images, checkpoints and services were unchanged.

Original CriderGPT code uses system OpenSSL for the separate continuity module and Vulkan system dependencies for compute. The isolated toolchain used Ubuntu glslang-tools 15.1.0 and libvulkan-dev 1.3.275, with system Mesa and Vulkan loader. Their redistribution remains governed by the respective upstream/package notices. PyTorch and Diffusers remain third-party dependencies. SD 1.5 attribution and CreativeML OpenRAIL-M terms apply to the existing model. A release-grade SBOM and legal distribution audit are pending.

## Remaining scope and rollback

Generic tensor operations beyond this fixture, convolution, attention, generic Vulkan autograd, Adam/AdamW validation, mixed precision, sustained resource controls, multi-GPU allocation, and heterogeneous synchronization are pending. Neither Stable Diffusion nor Andromeda has been trained on the RX 580. Future real-model runs require a supported execution backend and operation-specific gradient checks. The independent Continuity pilot is documented separately. Stage removal consists of stopping any manually initiated diagnostic and removing or archiving the private staging directory and optional API snapshot configuration. No production rollback is required.

## December 3, 2026 training-path recheck

The RX 580 2048SP reran the Vulkan fixture on the second physical host. GPU execution was verified, with a 0.447 ms median GPU submit-to-wait time and a maximum SGD update error of 2.38 × 10⁻⁸. The fixture remains independent of PyTorch and cannot execute a complete transformer or diffusion training graph.

The new `benchmarks/training_probe.py` ran one PEFT LoRA backward and AdamW update each on a small Llama and conditional diffusion U-Net on the PVE CPU. Both had finite losses and gradients and changed adapter parameters. CUDA, ROCm and XPU were rejected in the installed PVE training environment. The two hosts enumerated only AMD Vega and Polaris graphics, and the RX 580 host system Python had no PyTorch. These checks left production checkpoints untouched.

Before dispatching Andromeda fine-tuning, run the probe on a supported accelerator, then validate a protected checkpoint-specific smoke test, including memory headroom and adapter save/reload. The existing image launcher requires a CUDA build and exactly one visible NVIDIA device. The custom Polaris Vulkan backend still requires framework bindings, model-scale forward/backward operators and optimizer validation before it can replace that path.

## Verified RX 580 transformer block pilot

The isolated Vulkan build now includes `transformer.spv`. This fixed FP32 fixture trains one decoder-style block with two tokens, width two, and 28 synthetic parameters. It includes pre-RMS normalization, Q/K/V projections, causal scaled dot-product softmax attention, output projection, residual connections, a SwiGLU feed-forward layer, MSE, and four consecutive AdamW updates with persistent moment buffers. Each GPU lane computes an exact derivative for one weight using forward-mode differentiation. This intentionally duplicates forward work and is unsuitable for large models. The reference uses independent PyTorch reverse-mode autograd and AdamW in float64. It checks every output, gradient, optimizer moment, loss and updated weight at each step.

Verified on RADV Polaris10, PCI `1002:6fdf`. Loss decreased from 0.111427151 to 0.106049307. The worst discrepancy against the CPU reference was 2.07 × 10⁻⁷. The four GPU dispatches took 0.726 ms from submission to fence in this run. The original Vulkan fixture also passed using the updated host executable. No host driver, production job, or model checkpoint was changed.

Reproduce with the existing `backends/vulkan/build.sh` and run `python benchmarks/transformer_vulkan.py --build <artifacts> --expect-pci 1002 6fdf` in a PyTorch environment. On another host, capture the JSON from the built `benchmark` binary using `transformer.spv` and the selected Vulkan device index, then use `--capture` in the same verification command.

To train Andromeda on Vulkan, the next stage needs scalable reverse-mode kernels, tiled tensor layouts, RoPE, token embeddings, a language-model loss, multi-head support, runtime tensor and adapter loading, and measured performance and memory on a real checkpoint. This synthetic block changes the GPU evidence from arithmetic and a small ReLU network to transformer-block training. Full-checkpoint verification remains pending. The Intel Arc B570 remains untested on this infrastructure.

## Causal attention reverse pass pilot

The isolated Vulkan build now also produces `attention_backward.spv`. It computes stable causal softmax, attention output, and reverse-mode score, query, key, and value gradients in four dispatches. Its FP32 fixture uses eight tokens and width eight. It computes each causal logit once and shares logits across the workgroup. Attention gradients use the softmax Jacobian-vector product without a materialized Jacobian or a separate forward pass per parameter.

The RX 580 2048SP run passed against PyTorch float64 reverse-mode autograd. The largest absolute difference across all checked values was 3.89 × 10⁻⁸ and the four dispatches took 0.534 ms from submission to fence on this run. To reproduce, run the existing Vulkan benchmark host with `attention_backward.spv` and the RX 580 Vulkan device index, capture stdout as JSON, then run `python benchmarks/attention_backward.py <capture.json>` with PyTorch installed. This validates attention backward at fixture dimensions. A configurable tiled implementation, integration with projection and feed-forward gradients, and a checkpoint-specific run remain pending. No live workloads or training data were changed.

## Real Andromeda layer verification

A separate Vulkan kernel now executes layer zero of the local Andromeda checkpoint with two actual embedding rows. Its forward path uses width 960, 15 query heads, five keyed-value heads, RoPE, causal attention, RMSNorm, residual connections and a 2,560-wide SwiGLU. The same kernel runs a reverse-mode vector-Jacobian product through the frozen down, gate and up projections to the MLP input.

On the RX 580 2048SP, the forward output matched Hugging Face's CPU Llama decoder layer within a maximum absolute error of 2.83 × 10⁻⁴. The MLP input gradient matched independent CPU float64 autograd within 1.06 × 10⁻⁴. GPU submission to fence took 18.91 ms for the 12 dispatches. The Vulkan storage buffer was 39,485,448 bytes. This is buffer size, not measured peak VRAM or total host-to-host runtime. The original Vulkan diagnostic also passed with the updated executable.

The verifier is `benchmarks/andromeda_layer.py`. It stages only layer zero and two embeddings, preserves the original checkpoint, and verifies the RX 580 PCI ID before comparing results. This experiment did not run full-layer backpropagation, compute adapter weight gradients, or update a checkpoint. The remaining work is to connect real-size attention and RMSNorm backward to the verified MLP path, validate LoRA weight gradients and optimizer updates, then verify checkpoint save and reload. The binary fixture and derived weights were staged in private directories on the two authorized hosts. No drivers or live services were changed.

## Real-layer LoRA update and serialization

The layer-zero test now attaches a synthetic rank-four adapter to the real Andromeda MLP down projection. Vulkan uses real layer activations, a deterministic synthetic upstream gradient, and zero initial AdamW moments to calculate both low-rank gradients and an optimizer update. The adapter B gradient matched CPU PyTorch within 2.99 × 10⁻⁷, GPU B weights changed, and both updated matrices matched the CPU AdamW step. The verifier saved the GPU matrices to a private safetensors file, read them back, and compared their contribution to the projection to the CPU reference. Total GPU submission-to-fence time across all 16 dispatches was 19.79 ms in this run. The original Vulkan benchmark passed with the updated driver program.

This is an adapter-local step with a frozen layer and a synthetic upstream gradient. The safetensors file is a private fixture artifact. It is not an end-to-end PEFT checkpoint for deployment. Training on the 121-example dataset still requires a cross-entropy loss over real tokens, a full-model backward path to supply gradients, persistent optimizer state across dataset steps, and production-compatible adapter loading. No dataset training, production checkpoint updates, or driver changes were performed.

## Real-text hybrid LoRA smoke test

The first welding example in the technical clarification dataset passed a real-text hybrid training step. The local CPU ran the frozen Andromeda model, used shifted answer-only cross-entropy over 81 tokens including EOS, and computed the upstream residual gradient at the final layer. The RX 580 computed the rank-four adapter gradient for that layer's MLP down projection and applied the first AdamW update from zero moments. The GPU gradient matched PyTorch within 1.63 × 10⁻⁹. The CPU reference loss moved from 2.796397 to 2.795325 on that one example. The GPU matrices were checked against the CPU update and saved and reloaded exactly as a private safetensors artifact. GPU submission-to-fence time was 1.675 ms, excluding CPU computation, transfer and setup.

The pilot uses `benchmarks/andromeda_text_step.py` and `backends/vulkan/adapter_step.comp`. It trains one final-layer adapter with an initially zero B matrix, which makes A's first loss gradient zero. The GPU shader does not perform subsequent nonzero-B updates or preserve AdamW moments. The dataset run and GPU execution of the full language-model loss and backward path remain unverified. The base checkpoint and production services were unchanged.
