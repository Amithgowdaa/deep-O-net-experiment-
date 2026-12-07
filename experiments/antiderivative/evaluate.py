"""
Evaluate a trained DeepONet on the antiderivative operator G(u)(x) = integral_0^x u(t) dt.

Run from the repo root:
    python experiments/antiderivative/evaluate.py
    python experiments/antiderivative/evaluate.py --ckpt checkpoints/antiderivative/epoch_010000.pt

Prints metrics and saves plots + metrics.json to --out (default: results/antiderivative/eval).

Checks:
    1. Training history (from the checkpoint)
    2. Test metrics on the full sensor grid (new GRF functions, unseen seed)
    3. Best / median / 90th pct / worst predictions
    4. Error along x (incl. bias at x=0, where the true value is always 0)
    5. Out-of-distribution: other GRF length scales
    6. Functions with known exact antiderivatives
    7. Comparison of all checkpoints in the checkpoint folder
"""

import os
import sys
import glob
import json
import argparse

ROOT_DEFAULT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")                      # script: save figures, never open windows
import matplotlib.pyplot as plt


# ── Helpers ──────────────────────────────────────────────────────────────────
def load_model(path, device):
    from models.deeponet import DeepONet
    ck = torch.load(path, map_location=device, weights_only=False)
    d, mc = ck["config"]["data"], ck["config"]["model"]
    model = DeepONet(
        m=d["m"], d_y=1,
        hidden_dims_branch=mc["branch"]["hidden_dims"],
        hidden_dims_trunk=mc["trunk"]["hidden_dims"],
        p=mc["p"], activation=mc["branch"]["activation"],
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def predict_on_grid(model, u, x_grid, device):
    """u: (N, M) at the sensor grid -> predictions (N, M) at the same grid."""
    N, M = u.shape
    U = torch.tensor(np.repeat(u, M, axis=0), dtype=torch.float32, device=device)
    Y = torch.tensor(np.tile(x_grid, N)[:, None], dtype=torch.float32, device=device)
    return model(U, Y).cpu().numpy().reshape(N, M)


def metrics(pred, true):
    rel = np.linalg.norm(pred - true, axis=1) / (np.linalg.norm(true, axis=1) + 1e-8)
    return {
        "rel_l2_per_fn": rel,
        "rel_l2_mean": float(rel.mean()),
        "rel_l2_median": float(np.median(rel)),
        "rel_l2_p95": float(np.percentile(rel, 95)),
        "rel_l2_max": float(rel.max()),
        "rel_l2_global": float(np.linalg.norm(pred - true) / np.linalg.norm(true)),
        "mse": float(np.mean((pred - true) ** 2)),
        "max_abs": float(np.abs(pred - true).max()),
        "abs_err_at_x0": float(np.abs(pred[:, 0]).mean()),   # true s(0) = 0
    }


def make_test_set(x_grid, n, length_scale, seed):
    from data.generators.antiderivative import sample_grf, compute_antiderivative
    u = sample_grf(x_grid, n, length_scale, np.random.default_rng(seed))
    return u, compute_antiderivative(u, x_grid)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def evaluate(ckpt_path, out_dir, n_test=500, root=ROOT_DEFAULT):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_model(ckpt_path, device)
    d = ckpt["config"]["data"]
    M, ls_train = d["m"], d["grf"]["length_scale"]
    x_grid = np.linspace(*d["x_range"], M)
    summary = {"checkpoint": ckpt_path, "epoch": ckpt["epoch"], "params": model.count_params()}

    print(f"Checkpoint : {ckpt_path} (epoch {ckpt['epoch']})")
    print(f"Device     : {device} | params {model.count_params():,} | m={M} | train length scale={ls_train}")

    # 1. Training history
    print("\n[1] Training history")
    h = ckpt.get("history", {})
    if h.get("epoch"):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.semilogy(h["epoch"], h["train_loss"], label="Train MSE")
        ax.semilogy(h["epoch"], h["test_loss"], label="Test relative L2")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(True, alpha=.3); ax.legend()
        ax.set_title("Training history")
        save(fig, out_dir, "1_history.png")
        print(f"  final train MSE {h['train_loss'][-1]:.3e} | final test RelL2 {h['test_loss'][-1]:.3e}")
    else:
        print("  no history stored in this checkpoint")

    # 2. Test metrics on the full grid
    print(f"\n[2] Test metrics ({n_test} unseen functions, full {M}-point grid)")
    u_test, s_test = make_test_set(x_grid, n_test, ls_train, seed=123)
    s_pred = predict_on_grid(model, u_test, x_grid, device)
    res = metrics(s_pred, s_test)
    rel = res.pop("rel_l2_per_fn")
    for k, v in res.items():
        print(f"  {k:15s}: {v:.4e}")
    summary["test"] = res

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(rel, bins=50, color="#4C72B0")
    ax.axvline(np.median(rel), color="k", ls="--", label=f"median {np.median(rel):.3f}")
    ax.set_xlabel("Relative L2 error per function"); ax.set_ylabel("count"); ax.legend()
    ax.set_title("Error distribution over test functions")
    save(fig, out_dir, "2_error_hist.png")

    # 3. Best / median / worst
    print("\n[3] Best / median / worst predictions")
    order = np.argsort(rel)
    picks = {"best": order[0], "median": order[len(order) // 2],
             "90th pct": order[int(.9 * len(order))], "worst": order[-1]}
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 2.6 * len(picks)))
    for row, (name, i) in zip(axes, picks.items()):
        row[0].plot(x_grid, u_test[i], color="gray"); row[0].set_ylabel(f"{name}\nu(x)")
        row[1].plot(x_grid, s_test[i], "k-", lw=2, label="true")
        row[1].plot(x_grid, s_pred[i], "r--", label="pred")
        row[1].set_title(f"rel L2 = {rel[i]:.3f}", fontsize=9); row[1].legend(fontsize=8)
        for a in row:
            a.grid(True, alpha=.3)
    axes[-1][0].set_xlabel("x"); axes[-1][1].set_xlabel("x")
    fig.tight_layout()
    save(fig, out_dir, "3_predictions.png")

    # 4. Error along x
    print("\n[4] Error along x")
    abs_err = np.abs(s_pred - s_test)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(x_grid, abs_err.mean(0), label="mean |error|")
    ax.fill_between(x_grid, np.percentile(abs_err, 10, 0), np.percentile(abs_err, 90, 0),
                    alpha=.25, label="10 to 90 pct")
    ax.set_xlabel("x"); ax.set_ylabel("|s_pred - s_true|"); ax.grid(True, alpha=.3); ax.legend()
    ax.set_title("Error along the domain")
    save(fig, out_dir, "4_error_vs_x.png")
    print(f"  mean |pred(0)| = {res['abs_err_at_x0']:.4e} (should be 0)")

    # 5. Out-of-distribution length scales
    print("\n[5] Other GRF length scales")
    summary["length_scales"] = {}
    rows = []
    for ls in [0.05, 0.1, 0.2, 0.5, 1.0]:
        u_o, s_o = make_test_set(x_grid, 300, ls, seed=7)
        r = metrics(predict_on_grid(model, u_o, x_grid, device), s_o)
        r.pop("rel_l2_per_fn")
        summary["length_scales"][str(ls)] = r
        rows.append((ls, r["rel_l2_median"], r["rel_l2_mean"]))
        tag = "  <- training" if np.isclose(ls, ls_train) else ""
        print(f"  length_scale={ls:<5} median={r['rel_l2_median']:.4f} "
              f"mean={r['rel_l2_mean']:.4f} max={r['rel_l2_max']:.4f}{tag}")
    ls_arr, med, mean = map(np.array, zip(*rows))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.loglog(ls_arr, med, "o-", label="median"); ax.loglog(ls_arr, mean, "s-", label="mean")
    ax.axvline(ls_train, color="gray", ls=":", label="train length scale")
    ax.set_xlabel("GRF length scale"); ax.set_ylabel("relative L2")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    ax.set_title("Generalization across input smoothness")
    save(fig, out_dir, "5_length_scales.png")

    # 6. Known exact antiderivatives
    print("\n[6] Functions with known exact antiderivatives")
    x = x_grid
    cases = {
        "u = 1":           (np.ones_like(x),       x),
        "u = x":           (x,                     x ** 2 / 2),
        "u = cos(2*pi*x)": (np.cos(2 * np.pi * x), np.sin(2 * np.pi * x) / (2 * np.pi)),
        "u = sin(4*pi*x)": (np.sin(4 * np.pi * x), (1 - np.cos(4 * np.pi * x)) / (4 * np.pi)),
        "u = exp(x)":      (np.exp(x),             np.exp(x) - 1),
        "u = 0":           (np.zeros_like(x),      np.zeros_like(x)),
    }
    u_k = np.stack([c[0] for c in cases.values()])
    s_k = np.stack([c[1] for c in cases.values()])
    p_k = predict_on_grid(model, u_k, x_grid, device)
    summary["known_functions"] = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, name, st, sp in zip(axes.ravel(), cases, s_k, p_k):
        n = np.linalg.norm(st)
        err = float(np.linalg.norm(sp - st) / n) if n > 0 else float(np.abs(sp).max())
        summary["known_functions"][name] = err
        print(f"  {name:16s} err = {err:.4f}" + ("  (max |pred|, exact is 0)" if n == 0 else ""))
        ax.plot(x, st, "k-", lw=2, label="exact"); ax.plot(x, sp, "r--", label="pred")
        ax.set_title(f"{name}\nerr = {err:.3f}", fontsize=9); ax.grid(True, alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "6_known_functions.png")

    # 7. All checkpoints in the same folder
    print("\n[7] Checkpoints in the same folder")
    summary["checkpoints"] = {}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(ckpt_path), "*.pt"))):
        m_, c_ = load_model(f, device)
        r = metrics(predict_on_grid(m_, u_test, x_grid, device), s_test)
        summary["checkpoints"][os.path.basename(f)] = {
            "epoch": c_["epoch"], "rel_l2_median": r["rel_l2_median"],
            "rel_l2_mean": r["rel_l2_mean"], "rel_l2_max": r["rel_l2_max"]}
        print(f"  {os.path.basename(f):20s} epoch {c_['epoch']:6d} | median {r['rel_l2_median']:.4f} "
              f"| mean {r['rel_l2_mean']:.4f} | max {r['rel_l2_max']:.4f}")

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll outputs saved to: {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained DeepONet (antiderivative).")
    ap.add_argument("--root", default=ROOT_DEFAULT, help="repo root (default: inferred from this file)")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint path (default: <root>/checkpoints/antiderivative/final.pt)")
    ap.add_argument("--out", default=None,
                    help="output folder (default: <root>/results/antiderivative/eval)")
    ap.add_argument("--n-test", type=int, default=500, help="number of test functions")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    ckpt = args.ckpt or os.path.join(root, "checkpoints", "antiderivative", "final.pt")
    out = args.out or os.path.join(root, "results", "antiderivative", "eval")
    evaluate(ckpt, out, args.n_test, root)


if __name__ == "__main__":
    main()
