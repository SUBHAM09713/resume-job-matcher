import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAL, TEST = "#2a6fb0", "#c8862a"


def ndcg_chart(results, path):
    """One row per ranker: validation (new jobs AND new resumes) vs official test
    (new jobs, resumes already seen in training)."""
    path.parent.mkdir(exist_ok=True)
    names = list(results["test"])
    key = lambda n: results["val"][n]["ndcg@10"] if n in results["val"] else results["test"][n]["ndcg@10"]
    order = sorted(names, key=key)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=120)
    for i, n in enumerate(order):
        t = results["test"][n]["ndcg@10"]
        v = results["val"].get(n, {}).get("ndcg@10")
        if v is not None:
            ax.plot([v, t], [i, i], color="#cccccc", lw=2, zorder=1)
            ax.scatter(v, i, color=VAL, s=42, zorder=2)
            ax.annotate(f"{v:.2f}", (v, i), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color=VAL)
        ax.scatter(t, i, color=TEST, s=42, marker="D", zorder=2)
        ax.annotate(f"{t:.2f}", (t, i), xytext=(0, -12), textcoords="offset points",
                    ha="center", fontsize=7, color=TEST)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlim(0.45, 0.85)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("NDCG@10, averaged over job descriptions (higher = good fits ranked first)")
    ax.grid(axis="x", alpha=.3)
    ax.scatter([], [], color=VAL, label="validation: new jobs AND new resumes")
    ax.scatter([], [], color=TEST, marker="D", label="official test: new jobs, resumes seen in training")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
