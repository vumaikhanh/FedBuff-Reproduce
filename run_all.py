"""
Run the whole reproduction on a server, many runs in parallel.

  python run_all.py --phase 1 --jobs 16            # paper's Table 4 hyperparameters, 3 seeds
  python run_all.py --phase 2 --jobs 16            # sweep around them (seed 0)
  python run_all.py --phase 3 --jobs 16            # seeds 1, 2 for the best of the sweep
  python run_all.py --phase 1 2 --jobs 16 --device cuda     # phases can be combined

Finished runs (results_v2/*.json) are skipped, so the command can simply be re-run
after an interruption.  Logs: logs_v2/<run name>.log
"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

# Table 4 of the paper (CIFAR-10 column), read from the PDF page image
PAPER = {
    "fedbuff":  dict(eta_l=1.95e-4, eta_g=40.9,    beta=0.0, K=10),
    "fedasync": dict(eta_l=1.0e2,   eta_g=6.4e-5,  beta=0.0),
    "fedavgm":  dict(eta_l=1.0e1,   eta_g=1.02e-3, beta=0.9),
    "fedavg":   dict(eta_l=1.0e1,   eta_g=1.02e-3, beta=0.0),
    "fedprox":  dict(eta_l=1.0e1,   eta_g=1.02e-3, beta=0.0, mu=1e-3),
}
SWEEP = [0.1, 0.3, 3.0, 10.0, 30.0, 100.0]       # multipliers of the paper's eta_g


def cfg(algo, seed, mult=1.0, K=None, **over):
    c = dict(PAPER[algo]); c.update(over)
    c["eta_g"] = c["eta_g"] * mult
    if K is not None:
        c["K"] = K
    return dict(algo=algo, seed=seed, **c)


def phase1():   # Table 1 + Table 2 with the paper's own hyperparameters
    out = []
    for s in (0, 1, 2):
        for a in PAPER:
            out.append(cfg(a, s))
        out += [cfg("fedbuff", s, K=1), cfg("fedbuff", s, K=100)]
    return out


def phase2():   # sweep the server lr around the paper's value (seed 0)
    out = []
    for m in SWEEP:
        for a in ("fedbuff", "fedasync", "fedavgm", "fedavg"):
            out.append(cfg(a, 0, m))
        if m in (0.1, 0.3, 3.0, 10.0):
            out += [cfg("fedbuff", 0, m, K=1), cfg("fedbuff", 0, m, K=100)]
    return out


def name_of(c):
    k = f"_K{c['K']}" if c["algo"] == "fedbuff" else ""
    return (f"{c['algo']}{k}_C1000_etal{c['eta_l']:g}_etag{c['eta_g']:g}_b{c['beta']:g}"
            f"_mu{c.get('mu', 0):g}_s{c['seed']}")


def group_of(c):
    return c["algo"] + (f"_K{c['K']}" if c["algo"] == "fedbuff" else "")


def phase3(out_dir):  # seeds 1, 2 for the best seed-0 config of every group, if it is not the paper's
    best = {}
    for f in glob.glob(os.path.join(out_dir, "*.json")):
        r = json.load(open(f))
        if r["seed"] != 0:
            continue
        g = r["algo"] + (f"_K{r['K']}" if r["algo"] == "fedbuff" else "")
        key = (r["trips_to_target"] or 10**9, -r["best_acc"])
        if g not in best or key < best[g][0]:
            best[g] = (key, r)
    todo = []
    for g, (_, r) in best.items():
        c = dict(algo=r["algo"], eta_l=r["eta_l"], eta_g=r["eta_g"], beta=r["beta"], seed=0)
        if r["algo"] == "fedbuff":
            c["K"] = r["K"]
        if r["algo"] == "fedprox":
            c["mu"] = r["mu"]
        print(f"best {g}: eta_l={r['eta_l']:g} eta_g={r['eta_g']:g} beta={r['beta']:g} "
              f"-> trips_to_60={r['trips_to_target']}")
        for s in (1, 2):
            todo.append(dict(c, seed=s))
    return todo


def to_argv(c, a):
    argv = [sys.executable, "fedbuff.py", "--algo", c["algo"], "--seed", str(c["seed"]),
            "--eta_l", repr(c["eta_l"]), "--eta_g", repr(c["eta_g"]), "--beta", str(c["beta"]),
            "--data_root", a.data_root, "--out", a.out, "--device", a.device,
            "--threads", str(a.threads), "--max_trips", str(a.max_trips)]
    if "K" in c:
        argv += ["--K", str(c["K"])]
    if "mu" in c:
        argv += ["--mu", str(c["mu"])]
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", type=int, default=[1])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--threads", type=int, default=1, help="torch threads per run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--logs", default="logs_v2")
    ap.add_argument("--max_trips", type=int, default=600_000)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.logs, exist_ok=True)

    todo = []
    for p in a.phase:
        todo += {1: phase1, 2: phase2}[p]() if p in (1, 2) else phase3(a.out)
    seen, runs = set(), []
    for c in todo:
        n = name_of(c)
        if n in seen or os.path.exists(os.path.join(a.out, n + ".json")):
            continue
        seen.add(n); runs.append((n, c))
    print(f"{len(runs)} runs to do, {a.jobs} in parallel, device={a.device}")
    if a.dry:
        for n, _ in runs:
            print("  ", n)
        return

    t0, done = time.time(), [0]

    def work(item):
        n, c = item
        with open(os.path.join(a.logs, n + ".log"), "w") as log:
            rc = subprocess.call(to_argv(c, a), stdout=log, stderr=subprocess.STDOUT)
        done[0] += 1
        print(f"[{done[0]}/{len(runs)}] {'ok ' if rc == 0 else 'ERR'} {n}  "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(work, runs))
    print("all done")


if __name__ == "__main__":
    main()
