# Gated-Attention OV Circuit Surgery on 3D Camera & Spatial Reference Frames

**Does head-wise sigmoid output gating eliminate OV head superposition on 3D egocentric-vs.-allocentric spatial reasoning, isolating causally surgical 3D rotation heads?**

We train 12 strictly parameter-matched (~1.624M) causal RoPE Transformers across 4 architectures and 3 random seeds on an NVIDIA A10G GPU to solve non-commutative $SE(3)$ 3D camera-pose & reference-frame composition (6,000 train / 1,200 ID / 1,200 OOD sequences with mid-trajectory frame switches and persistent Token-0 landmark identity).

Our results uncover a sharp **Spectral–Causal Paradox**:
1. **Massive $W_{OV}$ Spectral Compression ($p = 0.00014$, Cohen's $d = -18.64$):** Head-wise sigmoid output gating (`Gated Attn (Head)`) compresses $W_{OV}^{(l,h)} = W_O^{(l,h)} W_V^{(l,h)}$ Participation Ratio from **16.33 ± 0.06** (Standard MHA) down to **14.60 ± 0.11**, improves OOD 3D camera translation accuracy (`0.520` vs `0.544`), achieves **100.0%** OOD object-identity & frame accuracy, and cuts cross-seed OOD rotation variance by **3.4×** (`±0.24°` vs `±0.82°` in `Gated-Elem`).
2. **Yet Lower Single-Head / Top-$k$ Surgical Yaw-Patching Recovery:** Contrary to the naive assumption that lower-rank $W_{OV}$ weights imply single-head causal localizability, sigmoid output gating *reduces* top-$k$ counterfactual yaw-flip recovery (**55.2%** for Gated-Head and **67.9%** for Gated-Elem vs. **80.8%** for Standard MHA at $k=8$) and lowers causal ablation Gini (**0.544** vs **0.596**, $p=0.022$), while lowering small-$k$ allocentric translation collateral drift (`0.0553` at $k=1$ vs `0.0729`).
3. **Zero Semantic Collateral Across All Models:** Patching yaw heads causes **0.000%** object-identity accuracy drop across $k=1\dots 8$, showing that discrete Token-0 landmark memory is cleanly orthogonal to continuous $SO(3)$ yaw circuits.

---

## Headline Results (3-Seed Mean ± SD, Parameter-Matched ~1.624M)

| Architecture | Params | OOD Geo (° ↓) | OOD Pos (m ↓) | OV PR (↓) | OV erank (↓) | Abl. Gini (↑) | Patch@2 Rec / Sel (↑) | Patch@8 Rec (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard MHA** | 1,623,640 | 17.96 ± 0.82 | 0.544 ± 0.015 | 16.33 ± 0.06 | 22.62 ± 0.01 | **0.596 ± 0.018** | 22.2% / **4.25** | **80.8%** |
| **Standard + QK-Norm** | 1,623,832 | **17.51 ± 0.80** | 0.531 ± 0.017 | 15.99 ± 0.07 | 22.56 ± 0.02 | 0.581 ± 0.012 | **22.9%** / 4.16 | **80.8%** |
| **Gated Attn (Head)** | 1,623,656 | 17.72 ± 0.46 | **0.520 ± 0.017** | **14.60 ± 0.11** | **22.15 ± 0.03** | 0.574 ± 0.009 | 15.9% / 3.33 | 55.2% |
| **Gated Attn (Elem)** | 1,624,024 | 18.04 ± **0.24** | 0.534 ± 0.009 | 15.08 ± 0.11 | 22.32 ± 0.04 | 0.544 ± 0.010 | 17.1% / 3.35 | 67.9% |

---

## Key Figures

### OV-Circuit Spectral Compression ($W_{OV} = W_O^h W_V^h$)
![OV Spectral Superposition](figures/fig2_ov_spectral_superposition.png)

### Counterfactual Yaw-Inversion Path Patching vs. Collateral Damage
![Surgical Yaw Patching](figures/fig4_surgical_yaw_patching.png)

### Per-Head Causal Zero-Ablation Attribution
![Causal Ablation Heatmaps](figures/fig3_causal_ablation_heatmaps.png)

### Real PyTorch Top-2 Yaw-Head Path Patching Trajectories
![3D Trajectory Surgery](figures/fig5_3d_trajectory_surgery.png)

---

## Deliverables & Repository Structure

- **Academic Paper (Compiled 7-Page PDF):** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex), [BibTeX](paper/references.bib))
- **Interactive Three.js 3D OV-Circuit Telescope & Research Blog (Vercel-ready):** [`blog/`](blog/) (with root [`vercel.json`](vercel.json))
  - Live interactive 3D camera frustum, landmark, ground-truth vs. yaw-inverted target, and real PyTorch forward-pass trajectories under single-head ablation ($\alpha=0$), sign inversion ($\alpha=-1$), and top-$k$ yaw path patching.
- **Raw Multi-Seed GPU Results:** [`results/experiment_results.json`](results/experiment_results.json), [`results/per_seed_metrics.csv`](results/per_seed_metrics.csv), [`results/telescope_trajectories.json`](results/telescope_trajectories.json)
- **Publication Figures (300 DPI PNG + SVG):** [`figures/`](figures/)
- **Reproducible PyTorch & Modal GPU Code:** [`modal_run.py`](modal_run.py), [`src/datasets.py`](src/datasets.py), [`src/models.py`](src/models.py), [`src/metrics.py`](src/metrics.py), [`src/experiment.py`](src/experiment.py), [`src/make_figures.py`](src/make_figures.py)

---

## Reproduce

```bash
# 1. Run all 12 parameter-matched GPU trainings + OV surgery eval on Modal A10G (~12 min)
modal run modal_run.py

# 2. Regenerate all 5 publication figures (PNG 300 DPI + SVG)
python3 src/make_figures.py

# 3. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 4. Run interactive Three.js OV-Circuit Telescope blog locally
cd blog && npm install && npm run dev
```
