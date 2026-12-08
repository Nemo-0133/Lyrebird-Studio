# Lyrebird Studio (Open-Core)

**Heterogeneous LLM Architectural Reforging & Live Fusion Verification Workbench**

Lyrebird merges heterogeneous pretrained language models from distinct architectures, hidden dimensions, RoPE frequencies, and tokenizers into a unified custom hidden dimension ($d_{\text{new}}$) and dual-pillar + ternary-gated room-tree topology on a single consumer 16 GB GPU.

## Open-Core Architecture

- **Transparent Open-Source Shell (MIT)**: `lyrebird_studio_ui.py` provides the collapsible-drawer studio UI, uncompressed FP16 reference runtime, live A/B comparison (P0 baseline vs. full fusion), and reproducible causal knockout benchmarks.
- **Native Reforging Core (GitHub Releases)**: Precompiled native binaries (`Lyrebird_NativeCore_Win64_cp311.zip`) execute streaming anatomy probing, cross-tokenizer surface compilation, and two-stage co-healing.
- **Dual Output Formats**:
  - **Standard Uncompressed FP16 (`.safetensors`)**: Open, directly auditable in Lyrebird Studio and ready for Hugging Face verification.
  - **Shrike Native Vault (`.teng_llm`)**: Compact (**62.2% smaller**) hardware-accelerated format built for seamless deployment into **[Shrike Engine](https://ternary-shrike.com)**.

## Quick Start

1. Install Python 3.11+ dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `Lyrebird_NativeCore_Win64_cp311.zip` from **GitHub Releases** and extract the native core files into the repository folder (optional if you only want to run/verify public FP16 weights).
3. Launch the workbench:
   ```bash
   python lyrebird_studio_ui.py
   ```

## Verified Benchmark Highlights (Lyrebird-1792-28L)

Evaluated on **32,768 tokens** (WikiText-2 test split) + strict 8-task execution suite (live Python unit tests & JSON parsing) + 2,848-token Needle-in-a-Haystack:

| Variant | Size | WikiText-2 CE (PPL) | Strict 8-Task (EOS Stop) | 2,848-Token NIAH |
| :--- | :---: | :---: | :---: | :---: |
| Native Host Baseline (1536d, 28L) | 3.09 GB | 2.5259 (12.50) | 8/8 (7/8) | — |
| `M0` Lyrebird P0-Only (1792d, 28L FP16) | 4.34 GB | 2.5375 (12.65) | 8/8 (7/8) | — |
| `M2` Guest Rooms Only (1792d FP16) | 4.34 GB | **2.5369 (12.64)** (`p=0.016`) | — | — |
| `M5` Half-Dose Fusion (`gamma=0.5`) | 4.34 GB | 2.5390 (12.67) (`p=0.067`) | — | — |
| `M4` Full Fusion FP16 (`.safetensors`) | 4.34 GB | 2.5605 (12.94) | **8/8 (7/8)** | **PASS** (Zero Loop) |
| `C4` Shrike Compact Vault (`.teng_llm`) | **1.64 GB (-62.2%)** | 2.6285 (13.85) | — | **PASS** (Zero Loop) |

### Engineering Notes on Calibration & Trade-offs

- **Why `M0` differs slightly from Native Host (`+0.0116` CE)**: `preserve_host` keeps 100% of the Host vocabulary and appends 4,096 orthogonal Guest-unique tokens at the tail, slightly widening the output softmax denominator without distorting native reasoning (`8/8` strict parity, `7/8` clean EOS).
- **Why `M2` improves WikiText-2 while full-dosage `M4` shows a minor `+0.0230` CE shift**: The ternary-gated Guest Room Tree (`M2`) delivers a statistically significant gain across 32,768 tokens (`36/64` windows won, `p = 0.0164`). By contrast, the secondary-pillar bridge is calibrated with a lightweight dialogue-weighted set (28 steps on a single GPU), biasing full-strength `M4` (`10.48%` Top-1 flip) toward concise instruction/chat phrasing rather than formal Wikipedia syntax. Lowering dosage to `0.5` (`M5`) restores statistical parity with `M0` (`p = 0.067`) while keeping live tuning sliders open in the Studio UI.
- **Why we avoid over-calibrating on small encyclopedic corpora**: Extending bridge calibration on small prose sets increases out-of-sample variance and encourages verbose chat preambles; keeping calibration short preserves crisp instruction following and exact EOS stopping.

## Paper, Weights & Shrike Engine Integration Status

- **Technical Paper (Preprint)**: 📄 [Zenodo Preprint (DOI: 10.5281/zenodo.24965729)](https://doi.org/10.5281/zenodo.24965729)
- **Pre-Reforged Weights (FP16)**: 🤗 [Hugging Face — radfgk/Lyrebird-1792-28L-FP16](https://huggingface.co/radfgk/Lyrebird-1792-28L-FP16)
- **Shrike Engine Compatibility Notice**: **[Shrike Engine](https://ternary-shrike.com)** is currently undergoing an integration upgrade to natively mount Lyrebird's dual-pillar + room-tree `.teng_llm` format. While the Lyrebird-specific Shrike adapter is being finalized, please verify reforged models using the built-in uncompressed FP16 runtime in **Lyrebird Studio**. You are still warmly welcome to download and try **[Shrike Engine](https://ternary-shrike.com)** today for ultra-compact ternary LLM compression and local inference on standard models!
