# Code walkthrough

## 1. `fl_medmnist/data.py`: Data Files

- `load_split(split)` downloads PathMNIST through the `medmnist` package and
  returns raw numpy arrays: images `uint8 [N, 28, 28, 3]`, labels `int64 [N]`.
  It's wrapped in `lru_cache`, so each process loads the data from disk once.
  `FLMED_FAKE_DATA=1` swaps in random images; this is only for tests and CI.
- `iid_partition` shuffles all indices and cuts them into 10 equal pieces.
- `dirichlet_partition` is the important one. For **each class** `c`:
  1. take every index with label `c` and shuffle it,
  2. draw `p ~ Dirichlet(α·1)`, a vector of 10 proportions that sum to 1,
  3. cut that class's indices at `cumsum(p)` and give piece `k` to client `k`.

  With α = 0.1, `p` is usually close to one-hot, so a class lands almost entirely
  on one or two clients. With α = 0.5 it's spread more. The loop retries until
  every client has at least 10 images.
- `load_client_data` gives each client its own train/val split (90/10) of its shard.
  The seed makes every partition reproducible, which matters because each client
  process rebuilds the partition independently and they must all agree.
- `to_tensor_dataset` converts HWC uint8 to CHW float in [-1, 1].

## 2. `fl_medmnist/model.py`: CNN Model

Three `Conv → GroupNorm → ReLU → MaxPool` blocks (28→14→7→3) and a two-layer
classifier: 132k parameters.

**Why GroupNorm and not BatchNorm?** BatchNorm keeps running mean/variance
statistics. In FL these get averaged across clients whose data distributions
differ, so the global model's statistics fit no one, and non-IID accuracy
suffers (Hsieh et al., 2020). GroupNorm normalises within each sample and has no
running statistics, so it averages cleanly. (Keeping BatchNorm but **not**
averaging it is FedBN, one of the follow-up ideas in `NEXT_EXPERIMENTS.md`.)

## 3. `fl_medmnist/task.py`: Local Training and Evaluation

`train()` is ordinary PyTorch SGD with one addition:

```python
global_params = [p.detach().clone() for p in model.parameters()]
...
if proximal_mu > 0:
    prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
    loss = loss + (proximal_mu / 2.0) * prox
```

That's all FedProx is on the client side: a penalty on how far the local weights
move from the global model during local training. With `mu = 0` the function is
plain FedAvg local training, so both strategies share the same code.

Note the **squared** L2 norm, as in the FedProx paper. (Flower's own docstring
example uses `.norm(2)` without squaring; the squared version is the one the
paper's analysis is about, and its gradient `mu·(w − w_global)` is simple.)

`evaluate()` returns loss, accuracy and macro-F1 from a confusion matrix.
Macro-F1 matters here: PathMNIST classes aren't perfectly balanced, and on
non-IID splits a model can look fine on accuracy while ignoring a rare class.

## 4. `fl_medmnist/client_app.py`: One Hospital/Client

Flower's newer **Message API** (Flower ≥ 1.21). A `ClientApp` registers two handlers:

- `@app.train()` receives a `Message` holding the global weights
  (`msg.content["arrays"]`) and a config (`msg.content["config"]`). It rebuilds
  its data shard from `context.node_config["partition-id"]`, loads the weights,
  trains, and replies with new weights and a `MetricRecord` containing
  `num-examples`. FedAvg uses that number as the client's weight when averaging.
- `@app.evaluate()` scores the received global model on the client's local
  validation set. This is the "how well does the global model serve *this*
  hospital" view.

`proximal-mu` only appears in the config when the server runs FedProx, so the
same client code serves both strategies.

`torch.set_num_threads(1)`: several clients run in parallel (one per CPU core),
and without this each would try to use every core and they'd slow each other down.

## 5. `fl_medmnist/server_app.py`: The Coordination/Global Server

`@app.main()` builds the strategy (`FedAvg` or `FedProx` from
`flwr.serverapp.strategy`) and calls `strategy.start(...)`, which runs the
rounds: sample clients → send weights → collect replies → aggregate → evaluate.

`central_evaluate` is passed as `evaluate_fn`, so after every round (and once
before round 1, as round 0) the server tests the global model on the official
test split. That test set is never given to any client, which keeps the
comparison fair across partitions.

At the end it writes `results/<name>.json` with the config and per-round history.

## 6. `fl_medmnist/run_one.py` and `run_experiments.py`: Running Model

`run_simulation()` starts Flower's simulation engine (Ray under the hood):
10 virtual clients, each with 1 CPU, so on a 4-core machine 4 train at a time.
`run_experiments.py` builds the 2 × 3 grid and launches each run in a fresh
subprocess (clean Ray state per run), passing the run's settings in the
`FLMED_EXPERIMENT` environment variable. Then it calls `make_report.py`.

## 7. `make_report.py`: Plots and Table

Reads every JSON, computes final accuracy, the mean ± std over the last 5 rounds
(less noisy than the last round alone), best round, macro-F1 and rounds to reach
80%, then draws the three figures and writes the README table.
