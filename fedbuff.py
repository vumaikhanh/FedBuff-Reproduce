"""
FedBuff reproduction, v2 — follows the authors' own simulator (Meta's FLSim,
github.com/facebookresearch/FLSim) as closely as possible.

Paper: Nguyen et al., "Federated Learning with Buffered Asynchronous
Aggregation", AISTATS 2022.  Setting reproduced: CIFAR-10, 5000 Dirichlet(0.1)
clients, concurrency 1000, metric = client trips to reach 60% accuracy.

What follows FLSim (file names refer to the FLSim repository):
  * model            SimpleConvNet (flsim/utils/example_utils.py): 4 x conv3x3
                     stride 1 padding 2, ONE shared GroupNorm(32,32)+ReLU+MaxPool
                     after every conv, dropout 0.1, Linear(288, 10)
  * client           1 local epoch of SGD, batch 32, LR-Norm: lr = eta_l * b / B
                     (LRBatchSizeNormalizer); delta = w_start - w_end
  * FedBuff          FedBuffAggregator: buffer = WEIGHTED_SUM of s(tau) * delta
                     (NOT divided by K); after K updates the server does one
                     SGD(eta_g, momentum beta) step with the buffer as gradient
  * FedAsync         AsyncAggregator, fed_async_aggregation: on every client,
                     grad = w_global_now - w_client_final, lr = eta_g * s(tau)
  * staleness        tau = number of server steps since the client downloaded;
                     s(tau) = 1 / (1 + tau) ** 0.5   (PolynomialStalenessWeight)
  * timing           clients start at a constant rate, training duration is
                     half-normal(sd = 1) (ConstantAsyncTrainingStartTimeDistr +
                     PerUserHalfNormalDurationDistribution); the rate is set so
                     that the average number of clients training = concurrency
  * FedAvg/FedAvgM/  SyncServer: `concurrency` uniformly sampled clients per
    FedProx          round, WEIGHTED_AVERAGE (by #examples) of deltas, server
                     SGD(eta_g, beta); FedProx adds mu/2 ||w - w_start||^2

Usage
  python fedbuff.py --algo fedbuff --eta_l 1.95e-4 --eta_g 40.9 --beta 0 --K 10
"""
import argparse, heapq, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------- data
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def load_cifar10(root):
    """<root>/cifar10.pt holds uint8 NHWC tensors (made by prepare_data.py);
    falls back to torchvision download."""
    cache = os.path.join(root, "cifar10.pt")
    if not os.path.exists(cache):
        import torchvision
        tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
        te = torchvision.datasets.CIFAR10(root, train=False, download=True)
        torch.save({"xtr": torch.from_numpy(tr.data), "ytr": torch.tensor(tr.targets),
                    "xte": torch.from_numpy(te.data), "yte": torch.tensor(te.targets)}, cache)
    d = torch.load(cache)
    prep = lambda x: (x.permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
    return prep(d["xtr"]), d["ytr"].long(), prep(d["xte"]), d["yte"].long()


def dirichlet_partition(labels, n_clients, alpha, seed=0):
    """Hsu et al. (2019): every client has the same number of samples; its class
    distribution q ~ Dir(alpha * uniform prior); samples drawn without
    replacement (a class that runs out is removed from q)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n_cls = int(labels.max()) + 1
    pools = [list(rng.permutation(np.where(labels == c)[0])) for c in range(n_cls)]
    per_client = len(labels) // n_clients
    clients = []
    for _ in range(n_clients):
        q = rng.dirichlet(alpha * np.ones(n_cls))
        mine = []
        for _ in range(per_client):
            avail = np.array([len(p) > 0 for p in pools], float)
            p = q * avail
            p = p / p.sum() if p.sum() > 0 else avail / avail.sum()
            mine.append(pools[rng.choice(n_cls, p=p)].pop())
        clients.append(np.array(mine, dtype=np.int64))
    return clients


# ---------------------------------------------------------------------- model
class SimpleConvNet(nn.Module):
    """Verbatim architecture of FLSim's SimpleConvNet (example_utils.py)."""
    def __init__(self, in_channels=3, num_classes=10, dropout_rate=0.1):
        super().__init__()
        self.out_channels, self.stride, self.padding = 32, 1, 2
        layers, in_dim = [], in_channels
        for _ in range(4):
            layers.append(nn.Conv2d(in_dim, self.out_channels, 3, self.stride, self.padding))
            in_dim = self.out_channels
        self.layers = nn.ModuleList(layers)
        self.gn_relu = nn.Sequential(                     # shared by all 4 convs
            nn.GroupNorm(self.out_channels, self.out_channels, affine=True),
            nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))
        num_features = self.out_channels * (self.stride + self.padding) ** 2   # 288
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        for conv in self.layers:
            x = self.gn_relu(conv(x))
        return self.fc(self.dropout(x.flatten(1)))


def get_flat(m):
    return torch.cat([p.data.view(-1) for p in m.parameters()])


def set_flat(m, flat):
    i = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(flat[i:i + n].view_as(p)); i += n


# --------------------------------------------------------------------- client
def client_train(model, w_start, x, y, args, gen):
    """One local epoch of minibatch SGD (no momentum) with LR-Norm.
    Returns delta = w_start - w_end."""
    set_flat(model, w_start)
    model.train()
    n, B = len(y), args.batch_size
    perm = torch.randperm(n, generator=gen).to(x.device)
    for s in range(0, n, B):
        bi = perm[s:s + B]
        lr = args.eta_l * (len(bi) / B if args.lr_norm else 1.0)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[bi]), y[bi])
        if args.mu > 0:                                    # FedProx
            w = torch.cat([p.view(-1) for p in model.parameters()])
            loss = loss + 0.5 * args.mu * ((w - w_start) ** 2).sum()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-lr)
    return w_start - get_flat(model)


# --------------------------------------------------------------------- server
class ServerSGD:
    """torch.optim.SGD semantics (momentum buffer b = beta*b + g; w -= lr*b)."""
    def __init__(self, w0, lr, beta):
        self.w, self.lr, self.beta = w0.clone(), lr, beta
        self.buf = None
        self.version = 0                                  # FLSim seqnum

    def step(self, grad, lr=None):
        lr = self.lr if lr is None else lr
        if self.beta > 0:
            self.buf = grad.clone() if self.buf is None else self.buf.mul_(self.beta).add_(grad)
            grad = self.buf
        self.w.add_(grad, alpha=-lr)
        self.version += 1


def staleness_weight(tau, exponent):
    return 1.0 / (1.0 + tau) ** exponent


@torch.no_grad()
def evaluate(model, w, x, y, bs=2500):
    set_flat(model, w); model.eval()
    return sum((model(x[s:s + bs]).argmax(1) == y[s:s + bs]).sum().item()
               for s in range(0, len(y), bs)) / len(y)


def half_normal_mean(sd):
    return sd * math.sqrt(2 / math.pi)


# ----------------------------------------------------------------------- run
def run(args):
    t0 = time.time()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dev = torch.device(args.device)

    xtr, ytr, xte, yte = load_cifar10(args.data_root) if args.dataset == "cifar10" else fake_data()
    parts = dirichlet_partition(ytr.numpy(), args.n_clients, args.alpha, seed=args.split_seed)
    parts = [p for p in parts if len(p)]
    xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
    cidx = [torch.as_tensor(p, device=dev) for p in parts]
    n_ex = np.array([len(p) for p in parts], float)
    print(f"[data] {len(parts)} clients, {n_ex.mean():.1f} samples/client", flush=True)

    torch.manual_seed(args.seed)                          # same init for every algo
    model = SimpleConvNet(dropout_rate=args.dropout).to(dev)
    srv = ServerSGD(get_flat(model), args.eta_g, args.beta)

    def train(cid, w):
        return client_train(model, w, xtr[cidx[cid]], ytr[cidx[cid]], args, gen)

    st = dict(history=[], trips=0, next_eval=0, reached=None, stale=[], conc=[])
    out_path = os.path.join(args.out, run_name(args) + ".json") if args.out else None

    def maybe_eval(force=False):
        if st["trips"] >= st["next_eval"] or force:
            acc = evaluate(model, srv.w, xte, yte)
            st["history"].append((st["trips"], srv.version, acc))
            if st["reached"] is None and acc >= args.target:
                st["reached"] = st["trips"]
            print(f"  trips={st['trips']:>7d} steps={srv.version:>6d} acc={acc:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            st["next_eval"] += args.eval_every

    def done():
        if not math.isfinite(srv.w.sum().item()):
            print("  [diverged]"); return True
        if args.stop_at_target and st["reached"] is not None:
            return True
        h = st["history"]                                  # dead run: still at chance
        if args.kill_at and st["trips"] >= args.kill_at and max(a for _, _, a in h) < args.kill_acc:
            print("  [stopped: no learning]"); return True
        return st["trips"] >= args.max_trips

    maybe_eval()
    if args.algo in ("fedavg", "fedavgm", "fedprox"):
        while not done():
            cids = rng.choice(len(parts), size=args.concurrency, replace=False)
            w0 = srv.w.clone()
            agg = torch.zeros_like(w0)
            for c in cids:
                agg += n_ex[c] * train(c, w0)
            srv.step(agg / n_ex[cids].sum())               # WEIGHTED_AVERAGE
            st["trips"] += args.concurrency
            maybe_eval()
    else:
        # ---------------- asynchronous, event driven (FLSim AsyncTrainingSimulator)
        rate = args.concurrency / half_normal_mean(args.duration_sd)
        K = args.K if args.algo == "fedbuff" else 1
        heap, busy, uid = [], set(), 0
        next_start = 0.0
        buffer, k = torch.zeros_like(srv.w), 0

        while not done():
            if not heap or next_start <= heap[0][0]:       # --- a client starts
                cid = int(rng.integers(len(parts)))
                while cid in busy:
                    cid = int(rng.integers(len(parts)))
                busy.add(cid)
                w_init = srv.w.clone() if args.algo == "fedasync" else srv.w
                delta = train(cid, w_init)
                dur = abs(rng.normal(0.0, args.duration_sd))
                heapq.heappush(heap, (next_start + dur, uid, cid, srv.version, delta,
                                      w_init if args.algo == "fedasync" else None))
                uid += 1
                next_start += 1.0 / rate
                continue
            # --------------------------------------------------- a client finishes
            _, _, cid, ver, delta, w_init = heapq.heappop(heap)
            busy.discard(cid)
            st["conc"].append(len(heap) + 1)
            tau = srv.version - ver
            st["stale"].append(tau)
            s = staleness_weight(tau, args.stale_exp)
            if args.algo == "fedbuff":
                buffer.add_(delta, alpha=s)                # WEIGHTED_SUM
                k += 1
                if k == K:
                    srv.step(buffer / K if args.agg == "mean" else buffer)
                    buffer.zero_(); k = 0
            else:                                          # fedasync
                w_final = w_init - delta
                srv.step(srv.w - w_final, lr=args.eta_g * s)
            st["trips"] += 1
            maybe_eval()
        print(f"[async] staleness mean={np.mean(st['stale']):.1f} max={np.max(st['stale'])}  "
              f"concurrency mean={np.mean(st['conc']):.0f}")

    maybe_eval(force=True)
    h = st["history"]
    res = dict(vars(args), trips_to_target=st["reached"], history=h,
               best_acc=max(a for _, _, a in h), final_acc=h[-1][2],
               staleness_mean=float(np.mean(st["stale"])) if st["stale"] else 0.0,
               concurrency_mean=float(np.mean(st["conc"])) if st["conc"] else args.concurrency,
               runtime_s=time.time() - t0)
    print(f"[done] {run_name(args)} trips_to_target={st['reached']} best={res['best_acc']:.4f} "
          f"({res['runtime_s']:.0f}s)", flush=True)
    if out_path:
        os.makedirs(args.out, exist_ok=True)
        json.dump(res, open(out_path, "w"))
    return res


def fake_data(n=5000, m=1000):
    g = torch.Generator().manual_seed(0)
    t = F.interpolate(torch.randn(10, 3, 8, 8, generator=g), size=32, mode="bilinear")
    def mk(k):
        y = torch.randint(0, 10, (k,), generator=g)
        return t[y] + 2.0 * torch.randn(k, 3, 32, 32, generator=g), y
    a, b = mk(n); c, d = mk(m)
    return a, b, c, d


def run_name(a):
    k = f"_K{a.K}" if a.algo == "fedbuff" else ""
    agg = "_mean" if (a.algo == "fedbuff" and a.agg == "mean") else ""
    return (f"{a.algo}{k}{agg}_C{a.concurrency}_etal{a.eta_l:g}_etag{a.eta_g:g}_b{a.beta:g}"
            f"_mu{a.mu:g}_s{a.seed}")


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="fedbuff",
                   choices=["fedbuff", "fedasync", "fedavg", "fedavgm", "fedprox"])
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "fake"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--n_clients", type=int, default=5000)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=1000)
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--eta_l", type=float, default=1.95e-4, help="client lr")
    p.add_argument("--eta_g", type=float, default=40.9, help="server lr")
    p.add_argument("--beta", type=float, default=0.0, help="server momentum")
    p.add_argument("--mu", type=float, default=0.0, help="FedProx")
    p.add_argument("--agg", default="sum", choices=["sum", "mean"],
                   help="FedBuff buffer: sum = FLSim/paper App. B.2; mean = Alg. 1 line 11")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr_norm", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--stale_exp", type=float, default=0.5)
    p.add_argument("--duration_sd", type=float, default=1.0)
    p.add_argument("--max_trips", type=int, default=600_000)
    p.add_argument("--target", type=float, default=0.60)
    p.add_argument("--stop_at_target", type=int, default=1)
    p.add_argument("--kill_at", type=int, default=100_000,
                   help="stop a run still below kill_acc after this many trips (0=off)")
    p.add_argument("--kill_acc", type=float, default=0.2)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results_v2")
    return p


if __name__ == "__main__":
    a = get_parser().parse_args()
    if a.algo in ("fedavg", "fedprox"):
        a.beta = 0.0
    if a.algo != "fedprox":
        a.mu = 0.0
    run(a)
