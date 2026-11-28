# Your own experiment

The benchmark covers **label skew**: hospitals see different mixes of tissue
classes. The thing it leaves out, and the thing that matters most in real
medical imaging, is **feature skew**: hospitals have different scanners,
staining protocols and image processing, so the *same* class looks different
from site to site. (It's also the same problem as mammography vendors differing
between hospitals.)

## Suggested experiment: "different hospitals, different stains" + FedBN

**Question:** When each client's images have a different colour/stain shift, does
keeping normalisation layers local (FedBN, Li et al., ICLR 2021) beat FedAvg and FedProx?

**Steps**

1. **Simulate stain shift.** In `data.py`, give each client a fixed, deterministic
   colour transform seeded by its `partition-id`: e.g. scale each RGB channel by a
   factor in [0.7, 1.3] and add a small brightness offset. Apply it to that client's
   train and val images (not to the server's test set, or make a separate
   "unseen hospital" test set with its own shift). Add a `--stain-shift` flag.
2. **Swap the model's norm layers.** Add a `SmallCNN(norm="batch")` option that uses
   `BatchNorm2d` instead of `GroupNorm`.
3. **Implement FedBN.** Simplest route: on the client, before loading the global
   weights, keep your own BatchNorm parameters and running stats and put them back
   after `load_state_dict`. Save them between rounds (e.g. in `context.state`, which
   Flower keeps per client). The server still averages everything; the client just
   ignores the averaged BN entries.
4. **Grid.** `{FedAvg + GroupNorm, FedAvg + BatchNorm, FedBN}` on IID labels with
   stain shift on, then repeat with Dirichlet α = 0.5.
5. **Measure** test accuracy as now, *and* average local validation accuracy
   (`local_val_accuracy` is already logged), because FedBN is about serving each
   hospital well.

**Why this one:** it's about 60 to 100 lines of your own code, touches every file,
gives a clean story for an interview ("label skew vs feature skew"), and connects
directly to your research on federated mammography across hospitals, without
using any of your research data or code.

## Smaller warm-ups (an hour each)

- **μ sweep.** `--only fedprox_dir0.1 --mu 0.001`, then `0.1`, then `1.0`. Plot
  final accuracy against μ.
- **Client drift on purpose.** `--local-epochs 5`. FedAvg should drop more than
  FedProx on α = 0.1, because more local steps means more drift.
- **Partial participation.** `--fraction-train 0.3` (3 of 10 clients per round).
- **Multiple seeds.** `--seed 1`, `2`, `3` and report mean ± std; this makes every
  claim in the README stronger.

## Bigger follow-ups (later)

- **FedAdam / FedYogi** (server-side optimisers, already in `flwr.serverapp.strategy`).
- **Explainability in FL:** compute Grad-CAM for the global model vs a client's
  local model on the same test images and see whether non-IID training changes
  *what* the model looks at.
- **Differential privacy:** wrap the strategy in
  `DifferentialPrivacyClientSideFixedClipping` and plot the privacy/accuracy trade-off.
