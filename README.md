# MORE-DTI: Multi-modal Orthogonal Representation Ensemble for Drug-Target Interaction Prediction

This repository provides the official implementation of **MORE-DTI**, a multi-modal drug-target interaction (DTI) prediction framework. It integrates **1D sequence**, **2D molecular graph**, and **3D structural** representations through **Mixture of Experts (MoE)** with **Orthogonal Weight Modification (OWM)** and **contrastive learning**.

## Overview

MORE-DTI encodes drugs and proteins from three complementary perspectives:

| Modality | Drug | Protein |
|----------|------|---------|
| 1D Sequence | SMILES (CNN) | Amino acid seq (CNN) |
| 2D Graph | Molecular graph (MPNN) | - |
| 3D Structure | Conformer (GVP) | PDB/AlphaFold (GVP) |

Drug modalities share a drug expert pool, while protein modalities share a separate protein expert pool. Valid routed elements are grouped by raw entity identity within each expert and modality. Entity-mean matrices define QR subspaces for cross-modal gradient projection; only the projected modality components are aggregated before the optimizer step. The fused representations are used by cross-attention for interaction prediction.

## Dependencies

- Python >= 3.10
- PyTorch >= 2.0.1
- DGL
- RDKit
- chemprop >= 1.6.1
- transformers >= 4.33.1
- torch-geometric
- scikit-learn, numpy, pandas, tqdm

Install with:

```bash
pip install -r requirements.txt
```

## Data Preparation

### 1. Dataset Format

Place your dataset under `data/{dataset_name}/raw/` with the following files:

**train.txt / test.txt** — each line contains a drug-target pair:
```
SMILES_STRING PROTEIN_SEQUENCE LABEL
```
- `LABEL`: 1 for positive interaction, 0 for negative

**sequence_to_uniprot.csv** — maps each protein sequence to its 3D structure:
| column | description |
|--------|-------------|
| sequence | protein amino acid sequence |
| file_path | path to PDB/mmCIF file |
| chosen_source | PDB or AlphaFold |
| match_start | sequence start index in structure |
| match_end | sequence end index in structure |
| chain_id | chain identifier |

### 2. Pretrained Models (Optional)

Some components can use pretrained models to enhance features. Place them under `PretrainedModels/`:
- `esm2_t30_150M_UR50D/` — ESM-2 for protein structure features
- `ChemBERTa-77M-MLM/` — ChemBERTa for drug 3D conformer features

These are optional; the model trains without them by default.

## Training

```bash
python train.py --dataset GPCR --seed 42
```

Key arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | GPCR | Dataset name |
| `--seed` | 42 | Random seed |
| `--Batch_size` | 32 | Batch size |
| `--Epoch` | 100 | Max training epochs |
| `--early_stop_nums` | 15 | Early stopping patience |
| `--depth` | 4 | MPNN message passing depth |
| `--protein_hidden_size` | 128 | Protein encoder hidden dim |
| `--hidden_size` | 128 | Drug encoder hidden dim |
| `--n_gram` | 3 | N-gram size for protein sequence |
| `--use_contrastive_loss` | True | Enable contrastive learning |
| `--contrastive_weight` | 0.05 | Contrastive loss weight |
| `--contrastive_temperature` | 0.1 | Contrastive temperature |
| `--moe_gate_weight` | 0.0 | MoE gate load-balancing weight |

Logs are saved to `log/{dataset}/` and checkpoints to `checkpoints/`.

## Project Structure

```
MORE-DTI/
├── train.py                    # Training entry point (supports all datasets)
├── convert_data.py             # Data format conversion
├── requirements.txt
├── models/
│   ├── DTIModel.py             # Core model: MoE, OWM, cross-attention
│   ├── MPNN.py                 # Message-passing neural network (drug graph)
│   ├── SmilesCNN.py            # SMILES 1D CNN encoder
│   ├── ProteinEncoder.py       # Protein sequence CNN + attention pooling
│   ├── MHA.py                  # Multi-head attention
│   ├── GVPEncoder.py           # Geometric Vector Perceptron (3D structure)
│   ├── DrugGVPEncoder.py       # Drug 3D conformer GVP
│   └── ProteinGraphEncoder.py  # Protein 3D graph encoder
├── utils/
│   ├── dataset.py              # Custom dataset with disk+memory caching
│   ├── losses.py               # Contrastive loss, ProjectionHead
│   ├── tools.py                # Seed setup, optimizer/scheduler
│   ├── ema.py                  # Exponential moving average
│   ├── protein_featurizer.py   # PDB/mmCIF → protein graph
│   ├── drug_3d_graph.py        # SMILES → 3D conformer graph
│   ├── gvp_data_utils.py       # GVP graph construction & batching
│   ├── mol_graph.py            # Molecular graph utilities
│   ├── pdb_graph.py            # PDB structure graph
│   └── cif2pdb.py              # mmCIF → PDB converter
└── data/
    ├── GPCR/                   # GPCR dataset
    ├── human/                  # Human dataset
    ├── BindingDB/              # BindingDB dataset
    ├── celegans/               # C. elegans dataset
    └── Independent/            # DrugBank dataset
```

## Entity-wise gradient projection

The training entry point imports `Model` and `collate_entity_batch` from `models/entity_mean_owm.py`. Entity IDs follow the dispatched tokens; padding positions are excluded before routing. Entity means are used both to extract modality-indexed gradient components and to construct the other-modality protection subspace. The first layer uses input activations and the second uses hidden activations after activation and dropout. No hook-based gradient decomposition is enabled.

For the total layer gradient G and QR row-space bases Q_m and Q_other, the update is:

```text
G_m = G Q_m Q_m^T
G_clean_m = G_m - G_m Q_other Q_other^T
G_updated = sum_m G_clean_m
```

One shared n-gram mapping is used across the encoded dataset splits; no split recreates its own token-index mapping.

### QR implementation

`row_basis` normalizes nonzero entity-mean rows, then applies reduced QR with column pivoting to their transpose (`scipy.linalg.qr`, `mode="economic"`, `pivoting=True`). The retained rank uses `max(N, D) * eps * abs(R[0, 0])` against the absolute diagonal of R. Both the source-modality basis and the other-modality protection basis use this procedure. QR runs on CPU and the basis returns to the input device; runtime has not yet been benchmarked. This version uses no SVD fallback and aggregates only projected modality components. Historical SVD experiment results are not QR results.
