# Restricted Boltzmann Machine for Multimodal Classification

A complete, from-scratch implementation of a Bernoulli Restricted Boltzmann Machine (RBM) in NumPy, used as an unsupervised feature learner for classifying **audio**, **video**, **XML**, and **text** datasets. The entire pipeline is self-contained (datasets are generated programmatically, no downloads) and runs automatically in GitHub Actions.

## Contents

1. [Theory](#1-theory)
2. [Architecture](#2-architecture)
3. [Pipeline design](#3-pipeline-design)
4. [Feature extraction per modality](#4-feature-extraction-per-modality)
5. [Project structure](#5-project-structure)
6. [Installation and usage](#6-installation-and-usage)
7. [Results](#7-results)
8. [Continuous integration](#8-continuous-integration)
9. [Design decisions and limitations](#9-design-decisions-and-limitations)
10. [References](#10-references)

---

## 1. Theory

### 1.1 Model definition

An RBM is an undirected energy-based model with one layer of visible units $\mathbf{v} \in \{0,1\}^{n_v}$ and one layer of hidden units $\mathbf{h} \in \{0,1\}^{n_h}$, connected by weights $\mathbf{W} \in \mathbb{R}^{n_v \times n_h}$ with visible biases $\mathbf{a}$ and hidden biases $\mathbf{b}$. There are no connections within a layer (this is the "restriction"), which makes inference tractable.

The energy of a joint configuration is

```math
E(\mathbf{v}, \mathbf{h}) = -\mathbf{a}^\top \mathbf{v} - \mathbf{b}^\top \mathbf{h} - \mathbf{v}^\top \mathbf{W} \mathbf{h}
```

which defines the joint probability through the Boltzmann distribution

```math
P(\mathbf{v}, \mathbf{h}) = \frac{1}{Z} e^{-E(\mathbf{v}, \mathbf{h})}, \qquad Z = \sum_{\mathbf{v}, \mathbf{h}} e^{-E(\mathbf{v}, \mathbf{h})}
```

where $Z$ is the (intractable) partition function.

### 1.2 Conditional independence

Because the graph is bipartite, the hidden units are conditionally independent given the visible units and vice versa:

```math
P(h_j = 1 \mid \mathbf{v}) = \sigma\left(b_j + \sum_i v_i W_{ij}\right), \qquad P(v_i = 1 \mid \mathbf{h}) = \sigma\left(a_i + \sum_j W_{ij} h_j\right)
```

with $\sigma(x) = \frac{1}{1 + e^{-x}}$. These two equations allow exact block Gibbs sampling: sample all of $\mathbf{h}$ given $\mathbf{v}$ in one step, then all of $\mathbf{v}$ given $\mathbf{h}$.

### 1.3 Learning with Contrastive Divergence

The gradient of the log-likelihood of the data with respect to a weight is

```math
\frac{\partial \log P(\mathbf{v})}{\partial W_{ij}} = \underbrace{\mathbb{E}_{\mathrm{data}}\!\left[ v_i h_j \right]}_{\mathrm{positive\ phase}} - \underbrace{\mathbb{E}_{\mathrm{model}}\!\left[ v_i h_j \right]}_{\mathrm{negative\ phase}}
```

The positive phase is easy to compute; the model expectation requires sampling from $P(\mathbf{v}, \mathbf{h})$, which is intractable. **Contrastive Divergence** (CD-$k$, Hinton 2002) approximates it by initialising a Gibbs chain at the data and running only $k$ steps:

```math
\Delta W_{ij} \approx \eta \left( \langle v_i h_j \rangle^{0} - \langle v_i h_j \rangle^{k} \right)
```

This implementation additionally uses momentum $\mu$ and $L_2$ weight decay $\lambda$:

```math
\Delta \mathbf{W}^{(t)} = \mu \, \Delta \mathbf{W}^{(t-1)} + \eta \left( \frac{1}{N}\left( \mathbf{V}_0^\top \mathbf{P}_{h_0} - \mathbf{V}_k^\top \mathbf{P}_{h_k} \right) - \lambda \mathbf{W} \right)
```

following the heuristics in Hinton's *Practical Guide to Training RBMs* (momentum 0.5 for the first epochs, then 0.9; small Gaussian weight initialisation; probabilities rather than samples in the final hidden update).

### 1.4 Free energy

For diagnostics (and the unit tests) the free energy of a visible vector is used, obtained by marginalising the hidden units analytically:

```math
F(\mathbf{v}) = -\mathbf{a}^\top \mathbf{v} - \sum_{j=1}^{n_h} \log\left(1 + e^{\,b_j + \mathbf{v}^\top \mathbf{W}_{:,j}}\right)
```

A trained RBM should assign lower free energy (higher probability) to data-like inputs than to random noise, and the test suite verifies exactly this property.

### 1.5 RBM as a feature extractor

After unsupervised training, the hidden activation probabilities

```math
\phi(\mathbf{v}) = P(\mathbf{h} = 1 \mid \mathbf{v}) = \sigma(\mathbf{b} + \mathbf{W}^\top \mathbf{v})
```

serve as a learned representation. A simple linear classifier (logistic regression) trained on $\phi(\mathbf{v})$ then performs the classification. This is the classic "pretrain then classify" recipe that preceded modern end-to-end deep learning.

---

## 2. Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {
    "primaryColor": "#ffffff",
    "primaryTextColor": "#000000",
    "primaryBorderColor": "#000000",
    "lineColor": "#000000",
    "clusterBkg": "#ffffff",
    "clusterBorder": "#000000",
    "edgeLabelBackground": "#ffffff",
    "fontSize": "18px"
}}}%%
graph TB
    subgraph RBM["Restricted Boltzmann Machine"]
        direction TB
        subgraph Hidden["Hidden layer h (96 units)"]
            H1((h1)); H2((h2)); H3((h3)); HD((...)); HN((h96))
        end
        subgraph Visible["Visible layer v (n_features units)"]
            V1((v1)); V2((v2)); V3((v3)); VD((...)); VN((vn))
        end
        V1 --- H1; V1 --- H2; V2 --- H1; V2 --- H3
        V3 --- H2; V3 --- HN; VN --- H3; VN --- HN
    end
    Visible -.->|"P(h=1|v) = sigmoid(b + W^T v)"| Hidden
    Hidden -.->|"P(v=1|h) = sigmoid(a + W h)"| Visible

    classDef bw fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000;
    class H1,H2,H3,HD,HN,V1,V2,V3,VD,VN bw;
    style RBM fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000
    style Hidden fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000
    style Visible fill:#ffffff,stroke:#000000,stroke-width:2px,color:#000000
    linkStyle default stroke:#000000,stroke-width:2px
```

No intra-layer connections exist, so each conditional factorises completely.

### Training loop (CD-1)

```mermaid
sequenceDiagram
    participant D as Data batch V0
    participant H as Hidden layer
    participant V as Visible layer
    participant P as Parameters W, a, b

    D->>H: Positive phase: Ph0 = sigmoid(V0 W + b)
    Note over D,H: positive statistics V0^T Ph0
    H->>V: Sample h0, reconstruct Pv = sigmoid(h W^T + a)
    V->>H: Sample v1, compute Ph1 = sigmoid(v1 W + b)
    Note over V,H: negative statistics v1^T Ph1
    H->>P: Update with momentum and weight decay
    P->>P: W += mu*dW_prev + lr*((pos - neg)/N - lambda*W)
```

---

## 3. Pipeline design

```mermaid
flowchart LR
    subgraph Sources["Raw data (generated)"]
        A["Audio<br/>waveforms 8 kHz"]
        B["Video<br/>16x32x32 clips"]
        C["XML<br/>documents"]
        D["Text<br/>documents"]
    end

    subgraph FE["Feature extraction"]
        A --> FA["STFT log-magnitude<br/>band statistics (96-d)"]
        B --> FB["Mean frame + motion map<br/>+ motion energy (143-d)"]
        C --> FC["Tag counts + depth<br/>+ structure stats (29-d)"]
        D --> FD["Normalised bag-of-words<br/>(85-d)"]
    end

    FA & FB & FC & FD --> S["Stratified train/test split<br/>then MinMax scale to [0,1]"]
    S --> R["Bernoulli RBM<br/>unsupervised CD-1 pretraining"]
    R --> T["Hidden representation<br/>phi(v) = P(h|v)"]
    T --> L["Logistic regression"]
    S --> BL["Baseline: logistic regression<br/>on raw scaled features"]
    L --> E["Evaluation: accuracy, macro F1,<br/>confusion matrix, JSON report"]
    BL --> E
```

Key methodological points, done "the right way":

- The scaler is **fit on the training split only** to avoid data leakage.
- The split is **stratified** so class balance is preserved.
- A **raw-feature baseline** is always reported next to the RBM result, so the contribution of the learned representation is measured honestly.
- Everything is **seeded** for full reproducibility.

---

## 4. Feature extraction per modality

The RBM expects fixed-length vectors in $[0,1]$, so each modality has a dedicated extractor that maps raw data to such a vector.

| Modality | Raw form | Features | Dim |
|---|---|---|---|
| Audio | 1 s waveform, 8 kHz | Hann-windowed STFT, $\log(1+\lvert X \rvert)$, 48 frequency bands, per-band temporal mean and standard deviation | 96 |
| Video | 16 frames of 32x32 grayscale | Downsampled temporal-mean frame (8x8), mean absolute frame-difference map (8x8), per-transition global motion energy (15) | 143 |
| XML | Parsed document tree | Counts of 26 vocabulary tags, element count, attribute count, maximum nesting depth | 29 |
| Text | Token stream | Term-frequency vector over an 85-word vocabulary, normalised to sum to 1 | 85 |

The synthetic generators are deliberately non-trivial: audio classes share spectra partially, video classes share appearance and differ only in motion, XML classes are realistic schemas parsed by a real XML parser, and text classes draw 35 percent of their words from a shared pool so the classes overlap.

To use **your own data**, replace the corresponding `make_dataset` while keeping `extract_features` as the contract: any function returning `(X, y)` with finite features plugs straight into the pipeline.

---

## 5. Project structure

```
rbm-multimodal-classifier/
├── .github/workflows/ci.yml        GitHub Actions: tests + full pipeline
├── pyproject.toml                  Package metadata and pytest config
├── requirements.txt
├── README.md
├── src/rbm_classifier/
│   ├── __init__.py
│   ├── rbm.py                      BernoulliRBM, CD-k, free energy
│   ├── pipeline.py                 End-to-end train/evaluate per modality
│   ├── cli.py                      Command-line interface
│   └── data/
│       ├── audio.py                Waveform synthesis + STFT features
│       ├── video.py                Clip synthesis + motion features
│       ├── xml_data.py             XML synthesis + structural features
│       └── text.py                 Document synthesis + bag-of-words
└── tests/
    ├── test_rbm.py                 7 unit tests for the RBM core
    ├── test_data.py                12 tests for generators/extractors
    └── test_pipeline.py            Integration tests + CLI tests
```

---

## 6. Installation and usage

```bash
git clone <your-repo-url>
cd rbm-multimodal-classifier
pip install -r requirements.txt
```

Run the test suite:

```bash
PYTHONPATH=src pytest -v
```

Run the full pipeline on all four modalities:

```bash
PYTHONPATH=src python -m rbm_classifier.cli --modality all --output results/report.json
```

Run a single modality with custom hyperparameters:

```bash
PYTHONPATH=src python -m rbm_classifier.cli --modality audio --hidden 128 --epochs 50 --verbose
```

Use the components programmatically:

```python
from rbm_classifier import BernoulliRBM, RBMConfig, run_modality

result = run_modality("text", n_hidden=96, n_epochs=30)
print(result.rbm_accuracy, result.confusion)
```

CLI options: `--modality {all,audio,video,xml,text}`, `--samples`, `--hidden`, `--epochs`, `--seed`, `--output`, `--verbose`, and `--min-accuracy` (exits non-zero below the threshold, used as a CI quality gate).

---

## 7. Results

Representative run (`--samples 60 --hidden 96 --epochs 25 --seed 42`, 25 percent held-out test set, three classes per modality so chance level is 33 percent):

| Modality | RBM + LogReg accuracy | Macro F1 | Raw baseline accuracy | Reconstruction MSE |
|---|---|---|---|---|
| Audio | 0.911 | 0.911 | 0.978 | 0.011 |
| Video | 1.000 | 1.000 | 1.000 | 0.018 |
| XML | 1.000 | 1.000 | 1.000 | 0.012 |
| Text | 1.000 | 1.000 | 1.000 | 0.035 |

Two honest observations a careful reader should make:

1. On these well-engineered features the raw baseline is already strong, and on audio it slightly beats the RBM representation. This matches the historical record: RBM pretraining helps most when features are raw and high-dimensional and labelled data is scarce, not when compact discriminative features already exist.
2. The reconstruction error decreasing monotonically (visible with `--verbose`) and the free-energy gap between data and noise (verified in tests) confirm the RBM is genuinely learning the data distribution, not merely passing data through.

---

## 8. Continuous integration

The workflow in `.github/workflows/ci.yml` runs on every push and pull request to `main`:

```mermaid
flowchart LR
    P["Push / PR"] --> T["Job: test<br/>matrix Python 3.10-3.12<br/>27 tests via pytest"]
    T -->|all pass| E["Job: pipeline<br/>full end-to-end run,<br/>all four modalities"]
    E --> G{"Quality gate:<br/>accuracy >= 0.80<br/>on every modality?"}
    G -->|yes| U["Upload results/report.json<br/>as build artifact"]
    G -->|no| F["Fail the build"]
```

Because all data is generated in-process, CI needs no dataset downloads, secrets, or GPUs; a full run completes in well under a minute. The `--min-accuracy 0.80` flag turns model quality into a hard build gate, so a regression in the RBM or the features fails the pipeline visibly.

To enable it: push this repository to GitHub; Actions picks up the workflow automatically. The JSON report for every run is downloadable from the run's Artifacts section.

---

## 9. Design decisions and limitations

**Why Bernoulli visible units with min-max scaling?** Values in $[0,1]$ are treated as expectations of Bernoulli variables, a standard and stable choice (it is what scikit-learn's `BernoulliRBM` does). A Gaussian-Bernoulli RBM would model continuous inputs more faithfully but is notoriously sensitive to learning rates; for a clear reference implementation, Bernoulli is the right trade-off.

**Why CD-1 and not PCD or CD-10?** CD-1 is the canonical algorithm, fast, and sufficient for feature learning. The `cd_k` hyperparameter is exposed in `RBMConfig` for experimentation.

**Why synthetic data?** It makes the project fully reproducible and CI-friendly with zero downloads, and each generator is designed so the classification task is real (overlapping spectra, shared appearance, shared vocabulary). The extractors are written against real raw formats (waveforms, frame tensors, parsed XML, token streams), so swapping in real datasets (for example UrbanSound8K, UCF101 frames, real XML corpora, 20 Newsgroups) only requires replacing the `make_dataset` functions.

**Limitations.** A single RBM is a shallow representation learner; stacking RBMs into a Deep Belief Network and fine-tuning end-to-end is the natural extension. The partition function is never computed, so true likelihoods are unavailable (free energy differences are used instead).

---

## 10. References

1. Hinton, G. E. (2002). Training Products of Experts by Minimizing Contrastive Divergence. *Neural Computation*, 14(8).
2. Hinton, G. E. (2012). A Practical Guide to Training Restricted Boltzmann Machines. In *Neural Networks: Tricks of the Trade*.
3. Hinton, G. E., Osindero, S., and Teh, Y. W. (2006). A Fast Learning Algorithm for Deep Belief Nets. *Neural Computation*, 18(7).
4. Fischer, A., and Igel, C. (2014). Training Restricted Boltzmann Machines: An Introduction. *Pattern Recognition*, 47(1).
