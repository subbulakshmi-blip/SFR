# SIFR-Net

**Signal-Informed Feature-Gated Residual Network** for predicting household battery
revenue (`Batt_revenue_hh`, €) in blockchain-enabled peer-to-peer (P2P) energy trading,
with SHAP explanations and a smart-contract layer for transaction validation and recording.

```
household records ─► preprocessing ─► energy-profile signal S ─► DWT ─► W
                         │ X_p                                         │
                         └──────────────► Z = [X_p, S, W] ◄────────────┘
                                             │
                         feature gate  G = σ(W_f ReLU(W_g Z + b_g) + b_f),  F = G ⊙ Z
                                             │
                         residual blocks H ← shortcut(H) + W₂ ReLU(W₁ H + b₁) + b₂
                                             │
                         linear regressor ─► ŷ (€)  ─► SHAP  /  EnergyTradeLedger (on-chain)
```

## Data

Prosumer Peer-to-Peer Trading Data (Kaggle: `pythonafroz/prosumer-peer-to-peer-trading-data`).
Download `final_dataset.csv` and place it at `data/final_dataset.csv`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python run_all.py                    # full pipeline (search + 5 seeds; slowest)
python run_all.py --skip-search      # use default wavelet / hyper-parameters
```

or step by step:

| Script | Purpose |
|---|---|
| `scripts/01_data_audit_and_eda.py` | column audit, duplicates, missing values, target-leakage screening, correlation matrix, revenue by EFC group |
| `scripts/02_train_sifrnet.py` | wavelet/level selection and hyper-parameter search on the validation split, multi-seed training, learning curves, actual-vs-predicted, residual analysis |
| `scripts/03_feature_configurations.py` | fixed model, cumulative input blocks (numeric → + profile → + DWT → + categorical) |
| `scripts/04_ablation_study.py` | pipeline-component ablation and architecture ablation (gate / residual) |
| `scripts/05_baseline_comparison.py` | LSTM, GRU, Transformer, CNN, InformerLite, SimpleRNN, TCN under the same protocol |
| `scripts/06_shap_explainability.py` | SHAP (permutation explainer, values in €), additivity check, learned gate weights |
| `scripts/07_blockchain_benchmark.py` | deploy `EnergyTradeLedger.sol`, submit test predictions, measure ledger performance |

All outputs go to `outputs/` (`results/` CSV/JSON, `figures/` PNG, `models/`, `predictions/`).

### Blockchain benchmark

Needs a local EVM node with unlocked accounts and a Solidity compiler:

```bash
anvil --block-time 2 --accounts 20 --gas-price 1000000000      # Foundry
python scripts/07_blockchain_benchmark.py --eth-eur <rate>
```

`py-solc-x` downloads solc 0.8.24 on first use. Offline alternative:
`solc --combined-json abi,bin blockchain/contracts/EnergyTradeLedger.sol > blockchain/build/combined.json`.

Measured quantities:

* **execution time**: `eth_call` of `submitTrade` (EVM execution of the validation logic, no mining)
* **confirmation time**: `eth_sendTransaction` → receipt, sequential submissions
* **success rate**: fraction of on-chain transactions with receipt status 1 (trades failing
  the contract conditions revert, e.g. negative predicted revenue)
* **throughput**: successful burst transactions / wall-clock time from first send to last receipt
* **cost**: `gasUsed × effectiveGasPrice`, in ETH, and in € when `--eth-eur` is given
* **verification**: retrieved on-chain records matching the submitted data

Confirmation time, throughput and cost depend on the node's block time and gas price;
report them together with the results (`results/blockchain_run_settings.json`).
The ledger validates and records trade data; it does not prove physical energy delivery
or settle payments.

## Methodological notes

* **Split**: 70 / 15 / 15 train / validation / test (`split_seed = 42`). `split_strategy = "group"`
  in `config.py` keeps all records of a household in one split.
* **No leakage from evaluation data**: imputers, encoder, robust scaler, DWT-coefficient scaler and
  target scaler are fitted on the training split only.
* **Target leakage**: features with |r| ≥ 0.95 with the target on the training split are removed;
  `Batt_revenue` is always reviewed (`results/target_relationship_review.csv`).
* **Target scale**: the model is trained on the min-max scaled target. MSE, RMSE, MAE and R² are
  reported on that scale; **MAPE is computed on the euro scale** (MAPE is undefined where the
  scaled target is 0). Euro-scale MSE/RMSE/MAE are also saved (`*_eur` columns).
* **Model selection**: checkpoint with the lowest validation MSE within the epoch budget (40);
  wavelet and hyper-parameters are chosen on validation RMSE. The test split is used only for
  reporting (test curves in the learning-curve figure are logged for visualisation, not selection).
* **Repeatability**: results are reported as mean ± std over 5 seeds; the reference seed (42) is
  used for figures, SHAP and the ledger benchmark.
* **Energy-profile signal**: `S = [Total_load, real_demand, total_gen, TotalPV, Imported,
  Exported, Demand_peak, Inj_peak]` (robust-scaled). It is an ordered representation of tabular
  indicators, not a measured waveform. Edit `Config.profile_indicators` to change it.
* **Baselines** read the feature vector as a one-channel sequence; InformerLite uses full
  attention with one distilling layer.

## Layout

```
src/sifrnet/      config, data, energy_profile (HEPS + DWT), features, models, train,
                  metrics, explain (SHAP), plots, ledger (web3 client), common
scripts/          numbered experiment scripts
blockchain/       contracts/EnergyTradeLedger.sol
run_all.py
```
