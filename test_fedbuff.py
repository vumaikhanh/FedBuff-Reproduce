"""Sanity / semantics tests for fedbuff.py (v2).  Run:  python test_fedbuff.py
Each test checks one behaviour that the FLSim source code (read by hand) has."""
import math, sys
import numpy as np
import torch
import fedbuff as fb

ok = 0


def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        sys.exit(1)
    ok += 1


# 1. model = FLSim SimpleConvNet: 4 convs, ONE shared GroupNorm(32,32), fc 288 -> 10
m = fb.SimpleConvNet()
n_params = sum(p.numel() for p in m.parameters())
expected = (3 * 32 * 9 + 32) + 3 * (32 * 32 * 9 + 32) + 2 * 32 + (288 * 10 + 10)
check("model parameter count", n_params == expected, f"{n_params}")
check("model output shape", m(torch.zeros(2, 3, 32, 32)).shape == (2, 10))
check("GroupNorm shared (one module)", sum(isinstance(x, torch.nn.GroupNorm) for x in m.modules()) == 1)

# 2. FedBuff server step = SGD on WEIGHTED_SUM of s(tau) * delta  (no division by K)
w0 = torch.randn(50)
deltas = [torch.randn(50) for _ in range(10)]
taus = [0, 3, 7, 1, 0, 12, 5, 5, 9, 2]
srv = fb.ServerSGD(w0, lr=0.7, beta=0.0)
buf = sum(fb.staleness_weight(t, 0.5) * d for t, d in zip(taus, deltas))
srv.step(buf)
manual = w0 - 0.7 * sum(d / math.sqrt(1 + t) for t, d in zip(taus, deltas))
check("FedBuff step = w - eta_g * sum_i s(tau_i) delta_i", torch.allclose(srv.w, manual, atol=1e-5))

# 3. server momentum = torch.optim.SGD semantics
p = torch.nn.Parameter(w0.clone()); opt = torch.optim.SGD([p], lr=0.3, momentum=0.9)
srv = fb.ServerSGD(w0, lr=0.3, beta=0.9)
for _ in range(4):
    g = torch.randn(50); p.grad = g.clone(); opt.step(); srv.step(g)
check("server momentum matches torch.optim.SGD", torch.allclose(p.data, srv.w, atol=1e-5))

# 4. FedAsync: eta_g * s = 1 and no staleness -> global model becomes the client model
w_init = torch.randn(50); delta = torch.randn(50)
srv = fb.ServerSGD(w_init, lr=1.0, beta=0.0)
srv.step(srv.w - (w_init - delta), lr=1.0)
check("FedAsync lr=1 -> w_global = w_client_final", torch.allclose(srv.w, w_init - delta, atol=1e-6))

# 5. LR-Norm: a client with b < B samples does one step with lr * b / B
x = torch.randn(10, 3, 32, 32); y = torch.randint(0, 10, (10,))
a = fb.get_parser().parse_args(["--eta_l", "0.5"])
m = fb.SimpleConvNet(dropout_rate=0.0); w = fb.get_flat(m).clone()
d1 = fb.client_train(m, w, x, y, a, torch.Generator().manual_seed(0))
a.lr_norm = 0; a.eta_l = 0.5 * 10 / 32
d2 = fb.client_train(m, w, x, y, a, torch.Generator().manual_seed(0))
check("LR-Norm: 10 samples, B=32 -> lr scaled by 10/32", torch.allclose(d1, d2, atol=1e-6))

# 6. Dirichlet split: 5000 clients x 10 samples, all 50k used once, non-iid
labels = np.repeat(np.arange(10), 5000)
parts = fb.dirichlet_partition(labels, 5000, 0.1, seed=0)
allidx = np.concatenate(parts)
check("split: 5000 clients x 10 samples, no duplicates",
      len(parts) == 5000 and all(len(p) == 10 for p in parts) and len(set(allidx)) == 50000)
dom = np.mean([np.bincount(labels[p], minlength=10).max() / 10 for p in parts])
check("split is non-iid (alpha=0.1)", dom > 0.6, f"mean share of dominant class = {dom:.2f}")

# 7. end-to-end async run on fake data: mean concurrency ~ C, staleness ~ C/K
args = fb.get_parser().parse_args(["--dataset", "fake", "--n_clients", "500", "--concurrency", "100",
                                   "--K", "10", "--max_trips", "3000", "--eval_every", "1000",
                                   "--eta_l", "0.1", "--eta_g", "0.3", "--out", "", "--kill_at", "0"])
r = fb.run(args)
check("async: mean concurrency ~ 100", 90 <= r["concurrency_mean"] <= 110, f"{r['concurrency_mean']:.1f}")
check("async: mean staleness ~ C/K = 10", 7 <= r["staleness_mean"] <= 13, f"{r['staleness_mean']:.1f}")
check("async: learns on fake data", r["best_acc"] > 0.3, f"{r['best_acc']:.2f}")

# 8. every algorithm runs end to end
for algo in ["fedasync", "fedavgm", "fedavg", "fedprox"]:
    a = fb.get_parser().parse_args(["--algo", algo, "--dataset", "fake", "--n_clients", "500",
                                    "--concurrency", "100", "--max_trips", "1000", "--eval_every", "500",
                                    "--eta_l", "0.1", "--eta_g", "0.1" if algo == "fedasync" else "1.0",
                                    "--beta", "0.9" if algo == "fedavgm" else "0", "--mu", "0.001",
                                    "--out", "", "--kill_at", "0", "--stop_at_target", "0"])
    r = fb.run(a)
    check(f"{algo} runs", r["history"][-1][0] >= 1000)

print(f"\nall {ok} checks passed")
