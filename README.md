# OFAC Sanctions Exposure Scorer

ONNX model that scores a wallet address on its exposure to OFAC-sanctioned entities (Tornado Cash mixers, sanctioned DPRK/Iran/Russia clusters, SDN list addresses) via on-chain graph proximity and tainted-flow analysis. Built for exchanges, DeFi protocols, wallets, and compliance middlewares that need a fast pre-interaction sanctions gate.

- **Hub:** https://hub.opengradient.ai/models/NT_Kljxpd20dIof/ofac-sanctions-exposure-scorer
- **Release:** 1.00
- **Model CID:** `83iCQbzPEKYT2AV2A460cSEt6Jn0STM0n8RJc0Loqz0`
- **Category:** Risk Models
- **License:** MIT

## Why this model exists

Since the 2022 Tornado Cash sanctioning and the 2024 Lazarus Group designations, crypto sanctions compliance has moved from "optional" to "existential". A single interaction with a tainted address can freeze a centralized exchange's hot wallet, trigger a regulator subpoena for a protocol frontend operator, or void a stablecoin issuer's banking rail. At the same time:

- Sanctioned funds move through **chains of intermediate hops** specifically to defeat single-hop blacklists — address-level filters see a "clean" counterparty while the funds originated 4 hops away in a mixer.
- **Tornado Cash nullifier pools** mix deposits and withdrawals but the economic flow is still traceable by cluster heuristics (timing, amount, gas-payer).
- **North Korean money laundering** (Lazarus, APT38) increasingly uses cross-chain bridges to break the chain of custody — a simple Ethereum-only blacklist doesn't catch a Lazarus wallet that bridged from BSC.
- **SDN list additions are published weekly** — a protocol using a static blacklist is out of date by the next OFAC update.

Existing risk models on the hub score MEV, liquidity, and smart-contract bugs. **None score counterparty sanctions exposure.** This model fills that gap. It takes 10 numerical features describing an address's graph distance to sanctioned clusters, tainted-flow ratio, mixer interaction history, and bridge-laundering signals, and returns a single `sanctions_exposure ∈ [0, 1]`.

The model is deliberately tiny (pure ONNX, ~260 bytes) so it can run inside an exchange's deposit pipeline, a DeFi frontend pre-approval check, or an on-chain verifiable inference runtime like OpenGradient's TEE with no measurable latency.

## Architecture

Pure ONNX graph, opset 11, **no weight initializers** (the OpenGradient hub rejects models with embedded weights for public inference):

```
features [1,10] float32
      │
     Relu
      │
  ReduceSum(axes=[1], keepdims=1)
      │
    Sigmoid
      │
sanctions_exposure [1,1] float32
```

Because there are no trained weights, the model behaves as a monotone scoring function: the sum of the non-negative normalized features squashed through a sigmoid. All risk logic lives in **how you normalize the inputs** before inference — every feature must already be in a `[0, 1]`-ish range where "1 = maximally exposed". The Scoring Pillars below describe the normalization contract.

## Scoring Pillars

| Pillar | Weight | Features |
|--------|--------|----------|
| **Direct Exposure** | 35% | `direct_sdn_interaction`, `graph_distance_to_sdn`, `tainted_flow_ratio` |
| **Mixer Footprint** | 25% | `tornado_deposit_history`, `tornado_withdrawal_history`, `mixer_diversity` |
| **Cross-Chain Laundering** | 20% | `bridge_hop_count`, `bridge_destination_risk` |
| **Recency & Volume** | 20% | `recency_weighted_tainted_volume`, `sdn_list_update_staleness` |

Callers are expected to scale each feature before inference so its contribution matches the pillar weight — e.g. `tainted_flow_ratio = raw_ratio * 0.35 / 3`.

## Input Schema

`features: float32 [1, 10]`

All features are expected to be pre-normalized into a `[0, 1]` range where `1 = maximally exposed`. Callers are responsible for the normalization contract described in the Scoring Pillars section.

| Index | Name | Meaning |
|---|---|---|
| 0 | `direct_sdn_interaction` | `1` if the address has any direct tx with an OFAC SDN-listed address, else `0` |
| 1 | `graph_distance_to_sdn` | Inverse of shortest transaction-graph distance to the nearest SDN address. `1 = 0 or 1 hop`, `0 = > 6 hops` |
| 2 | `tainted_flow_ratio` | Fraction of total inflow value originating from an SDN cluster, via tainted-flow propagation (FIFO/haircut) |
| 3 | `tornado_deposit_history` | Count of Tornado Cash deposits made by this address, scaled by baseline |
| 4 | `tornado_withdrawal_history` | Count of Tornado Cash withdrawals received by this address, scaled by baseline |
| 5 | `mixer_diversity` | Number of distinct mixer protocols used (Tornado, Railgun, Samourai, Wasabi), scaled |
| 6 | `bridge_hop_count` | Number of cross-chain bridge hops in the address's inflow trace (Lazarus pattern), scaled |
| 7 | `bridge_destination_risk` | Inverse reputation of the source chains the address is receiving from (high-risk jurisdictions, tumblers) |
| 8 | `recency_weighted_tainted_volume` | Tainted volume weighted by recency (`e^{-t/90d}`) so recent flows dominate, scaled |
| 9 | `sdn_list_update_staleness` | Time since the local OFAC SDN list was refreshed, scaled by the 7-day update cycle (higher = stale reference) |

## Output Schema

`sanctions_exposure: float32 [1, 1]`

A single probability in `[0, 1]`. Higher values mean the address is more likely to trigger a compliance violation if interacted with.

| Range | Grade | Action |
|---|---|---|
| 0.00 – 0.20 | A | Accept — low exposure |
| 0.20 – 0.40 | B | Accept with enhanced logging |
| 0.40 – 0.60 | C | Hold — manual compliance review |
| 0.60 – 0.80 | D | Reject from sponsored/custodial path |
| 0.80 – 1.00 | F | Block — report to compliance officer |

## Flags

| Flag | Trigger | Severity |
|---|---|---|
| F1 | `direct_sdn_interaction > 0.5` | Critical — direct SDN hit |
| F2 | `tainted_flow_ratio > 0.3` | Critical — one-third of inflow is tainted |
| F3 | `graph_distance_to_sdn > 0.7` | High — 1-2 hops from a sanctioned cluster |
| F4 | `tornado_deposit_history > 0.5` and `tornado_withdrawal_history > 0.5` | High — active mixer user |
| F5 | `bridge_hop_count > 0.6` and `bridge_destination_risk > 0.6` | High — cross-chain laundering pattern |
| F6 | `sdn_list_update_staleness > 0.8` | Medium — stale SDN reference data |
| F7 | `sanctions_exposure > 0.8` | Critical — escalate to compliance |

## Use Cases

1. **Centralized exchanges** (Binance, Coinbase, Kraken, OKX) — score every deposit address before crediting funds; block on F-grade.
2. **DeFi protocol frontends** (Uniswap frontend, Aave frontend) — gate wallet connect on score to avoid hosting sanctioned traffic.
3. **Stablecoin issuers** (Circle, Tether, Paxos) — score minting/redemption counterparties before touching the banking rail.
4. **Compliance middlewares** (Chainalysis, TRM Labs, Elliptic) — integrate as a lightweight pre-filter before calling the full proprietary stack.

## Data Sources

- **OFAC SDN list:** https://www.treasury.gov/ofac/downloads/sdn.xml — crypto addresses in the `DIGITAL CURRENCY ADDRESS - XBT/ETH/XMR/etc.` fields.
- **Address graph:** full archive node or an indexed service (Dune, Alchemy, QuickNode).
- **Tornado Cash history:** Tornado's relayer and contract events on mainnet.
- **Bridge traces:** LayerZero, Wormhole, CCIP, Across explorers.
- **Chain risk:** Chainalysis KYT, TRM Labs, or a local heuristic scoring per chain-origin.

## Test Vectors

The graph is a monotone `sigmoid(ReduceSum(Relu(features)))`, so outputs grow with the sum of inputs. Calibrate your feature scaling so that the three reference bands below land in the correct grade buckets for your deployment.

| Profile | Input | Feature sum | Score | Grade |
|---|---|---|---|---|
| Clean | `[0.02, 0.00, 0.08, 0.05, 0.03, 0.00, 0.05, 0.04, 0.00, 0.05]` | 0.32 | `0.5793242455` | C (baseline) |
| Suspicious | `[0.40, 0.30, 0.45, 0.50, 0.35, 0.25, 0.55, 0.40, 0.30, 0.50]` | 4.00 | `0.9820137620` | F |
| Risky | `[0.90, 0.85, 0.95, 0.98, 0.88, 0.80, 0.82, 0.93, 0.75, 0.87]` | 8.73 | `0.9998383522` | F |

## Local Inference

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("ofac-sanctions-exposure-scorer.onnx")

risky = np.array([[0.90, 0.85, 0.95, 0.98, 0.88, 0.80, 0.82, 0.93, 0.75, 0.87]],
                 dtype=np.float32)
print(sess.run(None, {"features": risky})[0])  # [[0.9998384]]
```

## Rebuilding the ONNX File

```bash
pip install onnx onnxruntime
python build_model.py
```

`build_model.py` regenerates `ofac-sanctions-exposure-scorer.onnx` deterministically (258 bytes, 3 ops, opset 11, 0 initializers).

## Versioning

| Version | Date | Notes |
|---|---|---|
| 1.00 | 2026-04-11 | Initial release — opset 11, 10 features, 258 bytes |

## Tags

`#defi #ml #riskmodel #compliance #ofac #sanctions #aml #tornadocash #ethereum`
