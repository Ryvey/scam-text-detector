"""Turn the saved results into tables and figures for the report.

Run:  uv run python -m scam_detector.analysis

Writes results/summary.md, results/errors.md, results/top_words.md and figures/*.png.
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from scam_detector.evaluate import RESULTS, ROOT, TEST_SETS, MODELS

FIGS = ROOT / "figures"
MODEL_NAMES = {"baseline": "tf-idf + LR", "lstm": "BiLSTM", "bert": "DistilBERT"}
REGIMES = {"": "Old data only", "_synth": "+ synthetic legit", "_updated": "+ 2022 scams",
           "_updated_synth": "+ both"}
COLORS = {"baseline": "#257de0", "lstm": "#f47230", "bert": "#00b894"}  # fixed order, one per model
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
rng = np.random.default_rng(0)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
})


def preds(model, test):
    path = RESULTS / "preds" / f"{model}_{test}.csv"
    return pd.read_csv(path) if path.exists() else None


def boot(values, n=2000):
    """Mean and 95% bootstrap interval of a 0/1 array (e.g. caught / missed)."""
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def available():
    return [m for m in MODEL_NAMES if (RESULTS / f"{m}.json").exists()]


def summary_table(models):
    rows = []
    for m in models:
        for suffix, regime in REGIMES.items():
            if preds(m + suffix, "test_old") is None:
                continue
            row = {"model": MODEL_NAMES[m], "training": regime}
            for test in TEST_SETS:
                d = preds(m + suffix, test)
                flag = d["prob"] >= 0.5
                mean, lo, hi = boot(flag[d["label"] == 1])
                row[f"{test} recall"] = f"{mean:.1%} [{lo:.0%}-{hi:.0%}]"
                if (d["label"] == 0).any():
                    mean, lo, hi = boot(flag[d["label"] == 0])
                    row[f"{test} false alarm"] = f"{mean:.1%} [{lo:.0%}-{hi:.0%}]"
            res = json.loads((RESULTS / f"{m}{suffix}.json").read_text())
            row["2026 F1"] = f"{res['test_2026']['f1']:.3f}"
            row["2026 ROC-AUC"] = f"{res['test_2026']['roc_auc']:.3f}"
            rows.append(row)
    table = pd.DataFrame(rows)
    text = ["# Results (95% bootstrap intervals in brackets)\n", table.to_markdown(index=False)]

    seeds_path = RESULTS / "lstm_seeds.json"
    if seeds_path.exists():
        seeds = json.loads(seeds_path.read_text())
        text.append("\n\n# BiLSTM across 5 random seeds (mean ± standard deviation)\n")
        srows = []
        for regime, runs in seeds.items():
            r = {"training": regime}
            for test, key in [("test_old", "recall"), ("test_2023", "recall"), ("test_2026", "recall"),
                              ("test_2026", "false_alarm_rate"), ("test_2026", "f1")]:
                v = np.array([run[test][key] for run in runs])
                r[f"{test} {key}"] = f"{v.mean():.1%} ± {v.std():.1%}" if key != "f1" else f"{v.mean():.3f} ± {v.std():.3f}"
            srows.append(r)
        text.append(pd.DataFrame(srows).to_markdown(index=False))
    (RESULTS / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def fig_drift(models):
    """Figure 1: recall on each test period, models trained on old data only."""
    fig, ax = plt.subplots(figsize=(6, 3))
    width = 0.8 / len(models)
    seeds_path = RESULTS / "lstm_seeds.json"
    seeds = json.loads(seeds_path.read_text())["old only"] if seeds_path.exists() else None
    for i, m in enumerate(models):
        x = np.arange(len(TEST_SETS)) + (i - (len(models) - 1) / 2) * width
        if m == "lstm" and seeds:  # BiLSTM: mean and standard deviation over 5 seeds
            runs = np.array([[r[t]["recall"] for t in TEST_SETS] for r in seeds]) * 100
            mean, err = runs.mean(axis=0), runs.std(axis=0)
            label = MODEL_NAMES[m] + " (5 seeds, \u00b1 1 sd)"
        else:  # one run, 95% bootstrap interval
            stats = [boot(preds(m, t).query("label == 1")["prob"] >= 0.5) for t in TEST_SETS]
            mean = np.array([s[0] for s in stats]) * 100
            err = np.array([[s[0] - s[1], s[2] - s[0]] for s in stats]).T * 100
            label = MODEL_NAMES[m] + " (95% interval)"
        ax.bar(x, mean, width - 0.03, color=COLORS[m], label=label)
        ax.errorbar(x, mean, yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for xi, v in zip(x, mean):
            ax.text(xi, 3, f"{v:.0f}", ha="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(TEST_SETS)), list(TEST_SETS.values()))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Scams caught (recall, %)")
    ax.set_title("Recall on each test period, models trained on 2011-12 data", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=len(models), fontsize=7.5)
    fig.savefig(FIGS / "fig1_drift.png")
    plt.close(fig)


def fig_regimes(models):
    """Figure 2: what each training regime does to recall and false alarms on the 2026 set."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
    width = 0.8 / len(models)
    for ax, (label, metric) in zip(axes, [(1, "Scams caught on 2026 set (%)"),
                                          (0, "Normal texts flagged on 2026 set (%)")]):
        seeds_path = RESULTS / "lstm_seeds.json"
        seeds = json.loads(seeds_path.read_text()) if seeds_path.exists() else None
        key = "recall" if label == 1 else "false_alarm_rate"
        for i, m in enumerate(models):
            vals, errs = [], []
            for suffix, regime in REGIMES.items():
                if m == "lstm" and seeds:  # BiLSTM: mean and spread over 5 seeds
                    runs = np.array([r["test_2026"][key] for r in seeds[regime.replace("Old data only", "old only")]])
                    vals.append(runs.mean() * 100)
                    errs.append(runs.std() * 100)
                else:
                    d = preds(m + suffix, "test_2026")
                    vals.append(np.nan if d is None else ((d["prob"] >= 0.5)[d["label"] == label]).mean() * 100)
                    errs.append(0)
            x = np.arange(len(REGIMES)) + (i - (len(models) - 1) / 2) * width
            ax.bar(x, vals, width - 0.03, color=COLORS[m], label=MODEL_NAMES[m] + (" (5 seeds)" if m == "lstm" and seeds else ""))
            if any(errs):
                ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
            for xi, v, e in zip(x, vals, errs):
                if not np.isnan(v):
                    ax.text(xi, v + e + 1.5, f"{v:.0f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(REGIMES)), ["Old data\nonly", "+ synthetic\nlegit", "+ 2022\nscams", "+ both"], fontsize=8)
        ax.set_title(metric, loc="left", color=INK, fontsize=9)
        ax.set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncols=len(models), fontsize=8)
    fig.suptitle("Effect of training data on the AI-written 2026 test set", x=0.01, y=1.06, ha="left", color=INK)
    fig.savefig(FIGS / "fig2_regimes.png")
    plt.close(fig)


def fig_categories(model):
    """Figure 3: share flagged as scam, by message type, before vs after updating."""
    cols, seed_file = {}, RESULTS / "lstm_seeds_test_2026.csv"
    use_seeds = model == "lstm" and seed_file.exists()
    seed_probs = pd.read_csv(seed_file) if use_seeds else None
    seed_names = {"": "old only", "_updated": "+ 2022 scams", "_updated_synth": "+ both"}
    for suffix in ["", "_updated", "_updated_synth"]:
        if use_seeds:  # average share flagged over the 5 seeds
            d = seed_probs[["label", "category"]].copy()
            runs = seed_probs[[c for c in seed_probs if c.startswith(seed_names[suffix] + " | seed")]]
            d["flag"] = (runs >= 0.5).mean(axis=1)
        else:
            d = preds(model + suffix, "test_2026")
            d["flag"] = d["prob"] >= 0.5
        cols[REGIMES[suffix]] = d.groupby(["label", "category"])["flag"].mean()
    table = pd.DataFrame(cols) * 100
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), gridspec_kw={"width_ratios": [1, 1]})
    for ax, label, title in [(axes[0], 1, "Scams: % caught (higher is better)"),
                             (axes[1], 0, "Normal texts: % wrongly flagged (lower is better)")]:
        t = table.loc[label].sort_values(table.columns[-1])
        ax.imshow(t.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(range(len(t)), [c.replace("_", " ") for c in t.index], fontsize=7.5)
        ax.set_xticks(range(len(t.columns)), [c.replace(" only", "\nonly").replace("+ ", "+\n") for c in t.columns], fontsize=7.5)
        ax.grid(False)
        for (r, c), v in np.ndenumerate(t.values):
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 55 else INK)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.tick_params(length=0)
    note = " (average of 5 seeds)" if use_seeds else ""
    fig.suptitle(f"{MODEL_NAMES[model]} on the 2026 set, by message type{note}", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_categories.png")
    plt.close(fig)


def fig_roc(models):
    """Figure 4: ROC curves on the 2026 set, old-data vs fully updated models."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for m in models:
        for suffix, style in [("", "--"), ("_updated_synth", "-")]:
            d = preds(m + suffix, "test_2026")
            if d is None:
                continue
            fpr, tpr, _ = roc_curve(d["label"], d["prob"])
            res = json.loads((RESULTS / f"{m}{suffix}.json").read_text())
            ax.plot(fpr * 100, tpr * 100, style, color=COLORS[m], lw=1.6,
                    label=f"{MODEL_NAMES[m]}, {REGIMES[suffix].lower()} (AUC {res['test_2026']['roc_auc']:.2f})")
    ax.plot([0, 100], [0, 100], ":", color=MUTED, lw=1)
    ax.set_xlabel("Normal texts flagged (%)")
    ax.set_ylabel("Scams caught (%)")
    ax.grid(True, axis="both")
    ax.set_title("ROC curves on the AI-written 2026 set", loc="left", color=INK)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.savefig(FIGS / "fig4_roc.png")
    plt.close(fig)


def fig_training(models):
    """Figure 5: training loss and validation F1 per epoch for the neural models."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for m in [m for m in models if m != "baseline"]:
        for suffix, style in [("", "--"), ("_updated_synth", "-")]:
            path = RESULTS / f"{m}{suffix}_history.json"
            if not path.exists():
                continue
            h = pd.DataFrame(json.loads(path.read_text()))
            lbl = f"{MODEL_NAMES[m]}, {REGIMES[suffix].lower()}"
            axes[0].plot(h["epoch"], h["train_loss"], style, color=COLORS[m], lw=1.6, marker="o", ms=3, label=lbl)
            axes[1].plot(h["epoch"], h["val_f1"], style, color=COLORS[m], lw=1.6, marker="o", ms=3, label=lbl)
    axes[0].set_title("Training loss", loc="left", color=INK, fontsize=9)
    axes[1].set_title("Validation F1 (old data)", loc="left", color=INK, fontsize=9)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[1].legend(fontsize=7)
    fig.savefig(FIGS / "fig5_training.png")
    plt.close(fig)


def errors(model):
    """The examples the model got most confidently wrong."""
    out = [f"# Most confident mistakes: {model}\n"]
    for test, label, title in [("test_2026", 1, "Missed scams (2026)"), ("test_2026", 0, "False alarms (2026)"),
                               ("test_2023", 1, "Missed scams (2023)")]:
        d = preds(model, test)
        wrong = d[(d["label"] == label) & ((d["prob"] >= 0.5) != label)]
        wrong = wrong.sort_values("prob", ascending=(label == 1)).head(8)
        out.append(f"\n## {title}: {len(d[(d['label'] == label) & ((d['prob'] >= 0.5) != label)])} total\n")
        for _, r in wrong.iterrows():
            cat = f" [{r['category']}]" if "category" in r and pd.notna(r.get("category")) else ""
            out.append(f"- ({r['prob']:.2f}){cat} {r['text']}")
    return "\n".join(out)


def top_words():
    out = ["# Words the logistic regression relies on most\n"]
    for suffix in ["", "_updated_synth"]:
        path = MODELS / f"baseline{suffix}.joblib"
        if not path.exists():
            continue
        pipe = joblib.load(path)
        vocab = np.array(pipe[0].get_feature_names_out())
        coef = pipe[1].coef_[0]
        order = np.argsort(coef)
        out.append(f"\n## {REGIMES[suffix]}\n")
        out.append("- Scam words: " + ", ".join(vocab[order[::-1][:20]]))
        out.append("- Normal words: " + ", ".join(vocab[order[:15]]))
    (RESULTS / "top_words.md").write_text("\n".join(out) + "\n")


def main():
    FIGS.mkdir(exist_ok=True)
    models = available()
    summary_table(models)
    fig_drift(models)
    fig_regimes(models)
    best = "lstm"  # the by-type breakdown uses the 5-seed BiLSTM average
    fig_categories(best)
    fig_roc(models)
    fig_training(models)
    (RESULTS / "errors.md").write_text(errors(best) + "\n\n" + errors(best + "_updated_synth") + "\n")
    top_words()
    print(f"\nFigures saved to {FIGS}")


if __name__ == "__main__":
    main()
