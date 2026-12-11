"""
Tables and figures for the report from results_v2/*.json.

  python summarize.py                 # -> report/ (tables .csv/.md, figures .png)

Table 1a  paper's Table 4 hyperparameters, mean ± std over 3 seeds
Table 1b  best server lr from our sweep, mean ± std over the seeds available
Table 2   FedBuff K = 1, 10, 100
Sweep     trips to 60% for every server lr tried (seed 0)
"""
import argparse, csv, glob, json, os
from collections import defaultdict
import numpy as np

PAPER_T1 = {"FedBuff K=10": 67.5, "FedAsync": 73.3, "FedAvgM": 122.7, "FedAvg": 386.7, "FedProx": 292.7}
PAPER_T2 = {"FedBuff K=1": "76.7 ± 9.6", "FedBuff K=10": "67.5 ± 7.4", "FedBuff K=100": "102.5 ± 2.0"}
PAPER_HP = {"fedbuff": 40.9, "fedasync": 6.4e-5, "fedavgm": 1.02e-3, "fedavg": 1.02e-3, "fedprox": 1.02e-3}


def label(r):
    return {"fedbuff": f"FedBuff K={r['K']}", "fedasync": "FedAsync", "fedavgm": "FedAvgM",
            "fedavg": "FedAvg", "fedprox": "FedProx"}[r["algo"]]


def reach(r, th):
    for t, _, a in r["history"]:
        if a >= th:
            return t
    return None


def cell(rs, th=0.6):
    v = [reach(r, th) for r in rs]
    cap = max(r["history"][-1][0] for r in rs)
    if any(x is None for x in v):
        ok = [x for x in v if x is not None]
        return f"> {cap // 1000}" + (f" ({len(ok)}/{len(v)} reached)" if ok else ""), None
    a = np.array(v) / 1000
    return (f"{a.mean():.1f} ± {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a.mean():.1f}"), a.mean()


def md_table(rows, head):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(r[h]) for h in head) + " |\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results_v2"])
    ap.add_argument("--save", default="report")
    a = ap.parse_args()
    os.makedirs(a.save, exist_ok=True)
    runs = {}
    for d in a.results:
        for f in glob.glob(os.path.join(d, "*.json")):
            runs[os.path.basename(f)] = json.load(open(f))
    runs = list(runs.values())
    if not runs:
        print("no results"); return

    groups = defaultdict(lambda: defaultdict(list))         # label -> eta_g -> runs
    for r in runs:
        groups[label(r)][(r["eta_l"], r["eta_g"], r["beta"])].append(r)

    def is_paper(r):
        return abs(r["eta_g"] - PAPER_HP[r["algo"]]) / PAPER_HP[r["algo"]] < 1e-6

    out = []
    # ---- Table 1a / 2a: paper hyperparameters
    order = ["FedBuff K=10", "FedAsync", "FedAvgM", "FedAvg", "FedProx"]
    rows, ref = [], None
    for m in order:
        rs = [r for hp in groups.get(m, {}).values() for r in hp if is_paper(r)]
        if not rs:
            continue
        c, mean = cell(rs)
        if m == "FedBuff K=10":
            ref = mean
        rows.append(dict(method=m, seeds=len(rs), **{"trips to 60% (k)": c},
                         **{"vs FedBuff": f"{mean / ref:.1f}x" if mean and ref else "-"},
                         **{"best acc": f"{np.mean([r['best_acc'] for r in rs]):.3f}"},
                         **{"paper (k)": PAPER_T1[m]}))
    if rows:
        out.append("## Table 1a: paper's hyperparameters (Table 4), concurrency 1000\n\n"
                   + md_table(rows, list(rows[0])))

    # ---- Table 1b: best server lr of the sweep
    def best_hp(m):
        best = None
        for hp, rs in groups.get(m, {}).items():
            r0 = [r for r in rs if r["seed"] == 0]
            if not r0:
                continue
            key = (reach(r0[0], 0.6) or 10**9, -r0[0]["best_acc"])
            if best is None or key < best[0]:
                best = (key, hp, rs)
        return best

    rows, ref = [], None
    for m in order + ["FedBuff K=1", "FedBuff K=100"]:
        b = best_hp(m)
        if not b:
            continue
        _, hp, rs = b
        c, mean = cell(rs)
        if m == "FedBuff K=10":
            ref = mean
        rows.append(dict(method=m, seeds=len(rs), **{"trips to 60% (k)": c},
                         **{"vs FedBuff K=10": f"{mean / ref:.1f}x" if mean and ref else "-"},
                         eta_l=f"{hp[0]:g}", eta_g=f"{hp[1]:g}", beta=f"{hp[2]:g}",
                         **{"x paper eta_g": f"{hp[1] / PAPER_HP[rs[0]['algo']]:g}"}))
    if rows:
        out.append("## Table 1b: best server learning rate from the sweep\n\n" + md_table(rows, list(rows[0])))

    # ---- Table 2: K
    rows = []
    for m in ["FedBuff K=1", "FedBuff K=10", "FedBuff K=100"]:
        rs_p = [r for hp in groups.get(m, {}).values() for r in hp if is_paper(r)]
        b = best_hp(m)
        rows.append({"K": m.split("=")[1],
                     "paper hp (k)": cell(rs_p)[0] if rs_p else "-",
                     "best swept hp (k)": cell(b[2])[0] if b else "-",
                     "paper Table 2 (k)": PAPER_T2[m]})
    out.append("## Table 2: buffer size K (trips to 60%, x1000)\n\n" + md_table(rows, list(rows[0])))

    # ---- sweep
    rows = []
    for m in order + ["FedBuff K=1", "FedBuff K=100"]:
        for hp, rs in sorted(groups.get(m, {}).items(), key=lambda kv: kv[0][1]):
            r0 = [r for r in rs if r["seed"] == 0]
            if r0:
                t = reach(r0[0], 0.6)
                rows.append(dict(method=m, eta_l=f"{hp[0]:g}", eta_g=f"{hp[1]:g}", beta=f"{hp[2]:g}",
                                 **{"x paper": f"{hp[1] / PAPER_HP[r0[0]['algo']]:g}"},
                                 **{"to 60% (k)": t // 1000 if t else "-"},
                                 **{"best acc": f"{r0[0]['best_acc']:.3f}"},
                                 **{"trips run (k)": r0[0]["history"][-1][0] // 1000},
                                 staleness=f"{r0[0].get('staleness_mean', 0):.0f}"))
    with open(os.path.join(a.save, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out.append("## Sweep (seed 0)\n\n" + md_table(rows, list(rows[0])))

    text = "\n".join(out)
    open(os.path.join(a.save, "tables.md"), "w").write(text)
    print(text)

    # ---- figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fname, methods, which in (("curves_paper_hp.png", order, "paper"),
                                  ("curves_best_hp.png", order, "best"),
                                  ("curves_K.png", ["FedBuff K=1", "FedBuff K=10", "FedBuff K=100"], "best")):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for m in methods:
            if which == "paper":
                rs = [r for hp in groups.get(m, {}).values() for r in hp if is_paper(r) and r["seed"] == 0]
            else:
                b = best_hp(m); rs = [r for r in b[2] if r["seed"] == 0] if b else []
            if rs:
                h = np.array(rs[0]["history"]); ax.plot(h[:, 0] / 1000, h[:, 2], label=m)
        ax.axhline(0.6, ls="--", c="grey", lw=0.8)
        ax.set_xlabel("client trips (×1000)"); ax.set_ylabel("test accuracy")
        ax.set_title({"paper": "Paper hyperparameters (Table 4), seed 0",
                      "best": "Best server lr from sweep, seed 0"}[which], fontsize=10)
        ax.legend(frameon=False, fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(a.save, fname), dpi=150); plt.close(fig)
    print(f"\nsaved to {a.save}/")


if __name__ == "__main__":
    main()
