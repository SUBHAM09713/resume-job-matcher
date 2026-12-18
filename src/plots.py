import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ndcg_chart(results, path):
    path.parent.mkdir(exist_ok=True)
    names = list(results["test"])
    key = lambda n: results["val"].get(n, results["test"][n])["ndcg@10"]
    order = sorted(names, key=key)
    y = range(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    ax.barh([i + 0.2 for i in y], [results["val"][n]["ndcg@10"] if n in results["val"] else 0 for n in order], 0.4,
            label="validation: new jobs AND new resumes", color="#2a6fb0")
    ax.barh([i - 0.2 for i in y], [results["test"][n]["ndcg@10"] for n in order], 0.4,
            label="official test: new jobs, resumes seen in training", color="#c8a24a")
    ax.set_yticks(list(y))
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlabel("NDCG@10 (higher = good fits ranked first)")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Ranking resumes for each job description")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
