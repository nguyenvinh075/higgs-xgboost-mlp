import argparse
import copy
import csv
import os
import platform
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import xgboost
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HIGGS_ROWS = 11_000_000
OFFICIAL_TEST_ROWS = 500_000
FEATURE_SETS = {"low": slice(1, 22), "all": slice(1, 29)}


def higgs_chunks(source):
    if source.suffix.lower() in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(source, "r") as file:
            features, targets = file["features"], file["targets"]
            if features.shape != (HIGGS_ROWS, 28) or targets.shape != (HIGGS_ROWS, 1):
                raise ValueError("Unexpected feature or target shape in the official HDF5 file.")
            for start in range(0, len(features), 200_000):
                end = start + 200_000
                yield np.column_stack((targets[start:end], features[start:end])).astype(np.float32)
    else:
        for chunk in pd.read_csv(source, header=None, dtype=np.float32, chunksize=200_000):
            yield chunk.to_numpy()


def prepare_data(source, output, pool_size, val_size, test_size, total_rows, official_test_rows):
    if output.suffix.lower() != ".npz":
        raise ValueError("The output filename must end in .npz.")
    train_end = total_rows - official_test_rows
    if min(pool_size, val_size, test_size) < 2 or pool_size + val_size > train_end:
        raise ValueError("Invalid train pool or validation size.")
    if test_size > official_test_rows:
        raise ValueError("Test size exceeds the official test partition.")

    rng = np.random.default_rng(42)
    train_rows = rng.choice(train_end, pool_size + val_size, replace=False)
    test_rows = train_end + rng.choice(official_test_rows, test_size, replace=False)
    requested_rows = np.concatenate([train_rows, test_rows])
    positions = np.argsort(requested_rows)
    sorted_rows = requested_rows[positions]
    data = np.empty((len(requested_rows), 29), dtype=np.float32)

    offset = 0
    for chunk in higgs_chunks(source):
        if chunk.shape[1] != 29:
            raise ValueError(f"Expected 29 columns, got {chunk.shape[1]}.")
        end = offset + len(chunk)
        left, right = np.searchsorted(sorted_rows, [offset, end])
        data[positions[left:right]] = chunk[sorted_rows[left:right] - offset]
        offset = end

    if offset != total_rows:
        raise ValueError(f"Expected {total_rows:,} rows, got {offset:,}. Use the complete UCI CSV.")
    if not np.isfinite(data).all() or not np.isin(data[:, 0], [0, 1]).all():
        raise ValueError("Invalid numeric features or labels in the selected data.")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        pool=data[:pool_size],
        val=data[pool_size:pool_size + val_size],
        test=data[pool_size + val_size:],
    )
    print(f"Saved {output} with {pool_size:,} pool, {val_size:,} validation, {test_size:,} test rows.", flush=True)


def xgboost_scores(x_train, y_train, x_val, y_val, x_test, seed, threads):
    model = xgboost.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        max_depth=8, learning_rate=0.1, n_estimators=500,
        early_stopping_rounds=20, random_state=seed, n_jobs=threads,
    )
    start = time.perf_counter()
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    seconds = time.perf_counter() - start
    return model.predict_proba(x_test)[:, 1], seconds, model.best_iteration + 1


def mlp_scores(x_train, y_train, x_val, y_val, x_test, seed, device, epochs):
    torch.manual_seed(seed)
    start = time.perf_counter()
    # Refit the scaler for each training subset to keep validation and test out of preprocessing.
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    train_features = torch.from_numpy(x_train)
    train_labels = torch.from_numpy(y_train)
    batch_generator = torch.Generator().manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x_train.shape[1], 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(inputs):
        model.eval()
        with torch.inference_mode():
            return np.concatenate([
                model(batch.to(device)).squeeze(1).cpu().numpy()
                for batch in torch.from_numpy(inputs).split(8192)
            ])

    best_auc = -float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_features), generator=batch_generator)
        for batch in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_features[batch].to(device)).squeeze(1)
            loss = loss_fn(logits, train_labels[batch].to(device))
            loss.backward()
            optimizer.step()

        auc = roc_auc_score(y_val, predict(x_val))
        if auc > best_auc + 1e-5:
            best_auc, best_epoch = auc, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 5:
            break

    model.load_state_dict(best_weights)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return predict(scaler.transform(x_test)), seconds, best_epoch


def run_benchmark(args):
    if args.mlp_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --mlp-device cpu.")
    if min(args.sizes) < 2 or args.threads < 1 or args.epochs < 1 or min(args.seeds) < 0:
        raise ValueError("Sizes must be at least two, threads and epochs positive, and seeds nonnegative.")
    torch.set_num_threads(args.threads)
    with np.load(args.data, allow_pickle=False) as dataset:
        pool, val, test = (dataset[name] for name in ("pool", "val", "test"))
    if max(args.sizes) > len(pool):
        raise ValueError(f"Largest training size exceeds the pool of {len(pool):,} rows.")
    if any(len(np.unique(split[:, 0])) != 2 for split in (val, test)):
        raise ValueError("Validation and test splits must contain both labels.")

    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["model", "features", "train_rows", "seed", "auc", "fit_seconds", "best_step", "device"]
    with (args.out / "results.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        (args.out / "run_info.txt").write_text(
            f"Arguments: {args}\nValidation rows: {len(val)}\nTest rows: {len(test)}\n"
            f"Platform: {platform.platform()}\nProcessor: {platform.processor()}\n"
            f"Python: {platform.python_version()}\nNumPy: {np.__version__}\n"
            f"XGBoost: {xgboost.__version__}\nPyTorch: {torch.__version__}\n",
            encoding="utf-8",
        )
        # A common order creates nested training subsets and pairs both models on the same rows.
        seed_orders = {seed: np.random.default_rng(seed).permutation(len(pool)) for seed in dict.fromkeys(args.seeds)}
        for size in sorted(set(args.sizes)):
            for seed, order in seed_orders.items():
                train = pool[order[:size]]
                y_train, y_val, y_test = (split[:, 0].copy() for split in (train, val, test))
                if len(np.unique(y_train)) != 2:
                    raise ValueError(f"Training set of {size} rows contains one class for seed {seed}.")
                for feature_name, columns in FEATURE_SETS.items():
                    inputs = [np.ascontiguousarray(split[:, columns]) for split in (train, val, test)]
                    x_train, x_val, x_test = inputs
                    for name in dict.fromkeys(args.models):
                        print(f"Training {name}, {feature_name}, n={size:,}, seed={seed}", flush=True)
                        if name == "xgboost":
                            device = "cpu"
                            scores, seconds, step = xgboost_scores(
                                x_train, y_train, x_val, y_val, x_test, seed, args.threads,
                            )
                        else:
                            device = args.mlp_device
                            scores, seconds, step = mlp_scores(
                                x_train, y_train, x_val, y_val, x_test, seed, device, args.epochs,
                            )
                        writer.writerow(dict(
                            model=name, features=feature_name, train_rows=size, seed=seed,
                            auc=roc_auc_score(y_test, scores), fit_seconds=seconds, best_step=step, device=device,
                        ))
                        file.flush()
    summarize(args.out)


def summarize(output):
    results = pd.read_csv(output / "results.csv")
    summary = results.groupby(["model", "features", "train_rows"])[["auc", "fit_seconds"]].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(output / "summary.csv", index=False)

    # Take the feature difference per seed before aggregating across the three seeds.
    paired = results.pivot(index=["model", "train_rows", "seed"], columns="features", values="auc")
    paired = paired.reindex(columns=["low", "all"]).dropna()
    deltas = (paired["all"] - paired["low"]).rename("delta_auc").reset_index()
    delta_summary = deltas.groupby(["model", "train_rows"])["delta_auc"].agg(["mean", "std", "count"]).reset_index()
    delta_summary.to_csv(output / "feature_effect.csv", index=False)

    sizes = sorted(summary.train_rows.unique())
    model_style = {"xgboost": ("XGBoost", "#174987"), "mlp": ("MLP", "#008171")}
    for metric, label in [("auc", "ROC-AUC trên tập test"), ("fit_seconds", "Thời gian huấn luyện (giây)")]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for (name, features), rows in summary.groupby(["model", "features"]):
            model_label, color = model_style[name]
            ax.errorbar(
                rows.train_rows, rows[f"{metric}_mean"],
                yerr=rows[f"{metric}_std"].fillna(0), marker="o", capsize=3,
                label=f"{model_label} ({21 if features == 'low' else 28} cột)",
                color=color, linestyle="--" if features == "low" else "-",
            )
        ax.set(xscale="log", xlabel="Số dòng huấn luyện (thang log)", ylabel=label)
        ax.set_xticks(sizes, [f"{n:,}".replace(",", ".") for n in sizes])
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output / f"{metric}.png", dpi=160)
        plt.close(fig)
    print(f"Results and plots saved in {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare XGBoost and MLP on the UCI HIGGS dataset.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Sample the original gzip CSV or HDF5 in chunks.")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--pool-size", type=int, default=1_200_000)
    prepare.add_argument("--val-size", type=int, default=50_000)
    prepare.add_argument("--test-size", type=int, default=OFFICIAL_TEST_ROWS)
    run = commands.add_parser("run", help="Train models and generate output tables and plots.")
    run.add_argument("data", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    run.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    run.add_argument("--models", choices=["xgboost", "mlp"], nargs="+", default=["xgboost", "mlp"])
    run.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    run.add_argument("--epochs", type=int, default=50)
    run.add_argument("--mlp-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_data(args.source, args.output, args.pool_size, args.val_size, args.test_size, HIGGS_ROWS, OFFICIAL_TEST_ROWS)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
