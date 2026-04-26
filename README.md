# LOB-Transformer Regime Retrieval Engine

> *"The market does not move through time like a river. It collapses through topology like a black hole. Every regime has already happened. The only question is whether your model can retrieve it."*

---

## Abstract

This repository implements a production-grade, custom Transformer architecture for **Limit Order Book (LOB) Level-2 regime classification and historical regime retrieval**. The model operates on raw L2 depth snapshots, projecting them onto a learned latent manifold and applying multi-head self-attention with rotary positional encoding to compute a **Cross-Asset Attention Manifold** — a geometric surface encoding the full pairwise similarity structure of the order book state-space.

The architecture is not a sequence model. It is a **graph operator on the non-Euclidean manifold of market microstructure states**, and it treats the problem of regime detection as **topological retrieval**: given a novel market configuration, retrieve the historical state whose latent geometry is nearest.

---

## The Keyhole Metaphor: Why LSTMs Are Dead

Every practitioner in quantitative finance who has deployed an LSTM in production has experienced the same pathology. The model trains. The model validates. The model reaches live markets and **the first macro-shock destroys it**.

This is not a training failure. It is an architectural failure, and it is deterministic.

### The LSTM as an Information Keyhole

An LSTM reads a sequence of market states one step at a time. At each step $t$, it compresses the entire history of the market into a single fixed-width vector — the hidden state $\mathbf{h}_t \in \mathbb{R}^d$. The information flow is governed by:

$$
\mathbf{f}_t = \sigma(\mathbf{W}_f[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)
$$
$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tanh(\mathbf{W}_c[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c)
$$

The cell state $\mathbf{c}_t$ is the **keyhole**: all information about months of LOB history must be squeezed through this single bottleneck. The forget gate $\mathbf{f}_t$ makes irreversible deletion decisions at every tick. When a macro-shock hits and the relevant historical regime is 6 months in the past, that memory has been exponentially decayed through hundreds of consecutive forget applications:

$$
\mathbf{c}_T \approx \left(\prod_{t=k}^{T} \mathbf{f}_t\right) \odot \mathbf{c}_{k-1} + \text{recent noise}
$$

Each $\mathbf{f}_t \in (0,1)^d$ element-wise. The product of hundreds of sub-unity vectors **vanishes to zero**. The 2008 flash crash structure is gone. The 2020 COVID bid-side collapse is gone.

**The keyhole is the architecture. The architecture is the failure.**

---

## The Transformer: Global Receptive Field Over Market State-Space

The LOBTransformer discards sequential processing entirely. It processes the entire sequence of LOB snapshots **simultaneously**, computing pairwise attention between every pair of market states:

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

The matrix $\mathbf{A} = \text{Softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}) \in \mathbb{R}^{T \times T}$ is the **Cross-Asset Attention Manifold**. Every entry $A_{ij}$ is a learned similarity score between market state at position $i$ and market state at position $j$. There is no bottleneck. There is no compression. There is no forgetting.

When a macro-shock arrives at position $T$, the model computes its query $\mathbf{q}_T$ and measures dot-product similarity against **every historical key** $\mathbf{k}_j$ simultaneously:

$$
A_{T,j} = \frac{\exp\!\left(\mathbf{q}_T^\top \mathbf{k}_j / \sqrt{d_k}\right)}{\sum_{j'} \exp\!\left(\mathbf{q}_T^\top \mathbf{k}_{j'} / \sqrt{d_k}\right)}
$$

If a snapshot from 400 steps ago has a latent geometry that matches the current shock, $A_{T,\,T-400}$ will be high — regardless of temporal distance. **The model bypasses 400 steps of noise and retrieves the exact historical regime in a single forward pass.**

---

## Architecture

```
LOBTransformer
│
├── LOBInputProjection
│   ├── Time2Vec: τ → [w₀τ + φ₀ | sin(wᵢτ + φᵢ)]    # Learnable temporal embedding
│   ├── LOB Linear Projection: (depth × 4) → d_model   # Normalized bid/ask flattening
│   └── Fusion Linear: 2×d_model → d_model             # Temporal-spatial fusion
│
├── [CLS] Token                                          # Regime classification anchor
│
└── TransformerEncoderLayer × L (Pre-LN)
    ├── LayerNorm → MultiHeadAttention (H heads, RoPE)
    │   ├── W_Q, W_K, W_V: d_model → d_k per head
    │   ├── RoPE: rotate Q,K by position angle
    │   ├── A = Softmax(QKᵀ / √d_k)                    # MANIFOLD — returned to caller
    │   └── Output projection W_O
    ├── Residual
    ├── LayerNorm → FeedForward: d_model → 4d_model → d_model (GELU)
    └── Residual

RegimeHead: x[:,0,:] → LayerNorm → Dropout → Linear → GELU → Linear → logits
```

### Time2Vec

Standard sinusoidal encodings assume uniform tick spacing — violated by every real feed. Time2Vec maps raw scalar timestamps to a mixed linear-periodic vector with **learnable frequencies**:

$$
\mathbf{t2v}(\tau)_i = \begin{cases} w_0\,\tau + \phi_0 & i = 0 \\ \sin(w_i\,\tau + \phi_i) & 1 \leq i \leq k{-}1 \end{cases}
$$

### Rotary Positional Encoding (RoPE)

Applied directly to Q and K inside each head. Guarantees that the inner product depends only on **relative position**:

$$
\langle\,\text{RoPE}(\mathbf{q}, m),\;\text{RoPE}(\mathbf{k}, n)\,\rangle = f(m - n)
$$

The correct inductive bias for regime retrieval: structural similarity between two LOB states depends on their temporal distance, not their absolute batch position.

---

## Project Structure

```
lob-transformer/
├── requirements.txt
├── research.py          # Visualization: regime dynamics + attention heatmap
├── train.py             # Full training loop with AdamW + CosineAnnealing
└── src/
    ├── model.py         # LOBTransformer, MultiHeadAttention, Time2Vec, RoPE
    └── data_loader.py   # LOBSynthesizer, LOBDataModule, LOBSequenceDataset
```

---

## Installation

```bash
git clone https://github.com/your-org/lob-transformer.git
cd lob-transformer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Research & Visualization

Synthesizes 5 000 LOB snapshots, runs a single forward pass, and saves two plots:
- `lob_regime_dynamics.png` — mid price, spread, and regime sequence
- `attention_heatmap.png` — Cross-Asset Attention Manifold (final layer, head 1)

```bash
python research.py
```

### Training

```bash
python train.py
```

Trains for 10 epochs on 30 000 synthesized snapshots. Saves best checkpoint to `best_lob_transformer.pth`.

---

## Default Configuration

| Hyperparameter | `research.py` | `train.py` | Note |
|---|---|---|---|
| `d_model` | 128 | 128 | Latent dimension |
| `num_heads` | 4 | 4 | $d_k = 32$ per head |
| `num_layers` | 4 | 4 | Encoder depth |
| `d_ff` | 512 | 512 | $4 \times d_{\text{model}}$ |
| `lob_depth` | 10 | 10 | L2 price levels per side |
| `seq_len` | 64 | 64 | Snapshot window |
| `num_steps` | 5 000 | 30 000 | Synthesized ticks |
| `batch_size` | — | 64 | — |
| `lr` | — | 3e-4 | AdamW |
| `epochs` | — | 10 | CosineAnnealing decay |
| `label_smoothing` | — | 0.1 | CrossEntropyLoss |
| `grad_clip` | — | 1.0 | `clip_grad_norm_` |

---

## Regime Simulation

The data synthesizer generates 4 market regimes via a Markov chain:

| Regime | Label | Spread (mean) | Volatility | Depth Skew |
|---|---|---|---|---|
| 0 | Calm | 0.01 | 0.05% | 1.00 |
| 1 | Elevated | 0.04 | 0.20% | 0.60 |
| 2 | Stressed | 0.08 | 0.50% | 0.30 |
| 3 | Crisis | 0.15 | 1.20% | 0.15 |

Transition matrix (row = current regime, column = next):

$$
\mathbf{P} = \begin{pmatrix} 0.970 & 0.020 & 0.007 & 0.003 \\ 0.050 & 0.900 & 0.040 & 0.010 \\ 0.020 & 0.060 & 0.880 & 0.040 \\ 0.010 & 0.040 & 0.050 & 0.900 \end{pmatrix}
$$

Feature normalization in `LOBFeatureEngineer`: bid/ask prices are converted to **basis-point deviations** from the best bid ($\times 10^4$); sizes are normalized per-snapshot by their maximum.

---

## Output Files

| File | Script | Description |
|---|---|---|
| `lob_regime_dynamics.png` | `research.py` | Mid price · spread · regime label time-series |
| `attention_heatmap.png` | `research.py` | $\mathbf{A} \in \mathbb{R}^{65 \times 65}$ attention manifold (64 ticks + CLS) |
| `best_lob_transformer.pth` | `train.py` | Best-validation-accuracy model checkpoint |

---

## Citation

```bibtex
@software{lob_transformer_2024,
  title  = {{LOB-Transformer Regime Retrieval Engine}},
  author = {HFT Research Division},
  year   = {2024},
  note   = {Custom PyTorch Transformer for L2 Order Book regime classification
            with Cross-Asset Attention Manifold extraction},
}
```

---

*The market has no memory. The Transformer does.*