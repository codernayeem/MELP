"""Training of the two towers.

Each step draws a batch of distinct training identities and, for every identity, one face row and one voice row
(uniformly among its rows). Identities are drawn with fixed per-group shares (configs/system.yaml, train.shares;
uniform inside a group). A fraction of the batches (train.hard_batches) is instead one anchor identity plus its
nearest same-gender identities (similarity of identity centroids in the first face and first voice encoder),
each repeated batch // hard_ids times.

Loss: bidirectional multi-positive supervised contrastive loss between the face and voice embeddings of the batch
(positives = same identity, temperature model.tau), plus the same loss restricted to same-gender negatives
(weight model.w_wg). AdamW, linear warm-up and cosine decay over train.steps; training stops after
train.stop updates.

    python -m fvmatch.train [--out checkpoints/model.pt] [--holdout]    # --holdout: validation identities left out
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fvmatch import data as D
from fvmatch import paths
from fvmatch.model import Center, Model, blocks_of, cosine_schedule

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HOST_BANK_BYTES = 6 * 2**30  # a larger bank stays in host RAM; only the drawn rows go to the GPU


def to_gpu(x: np.ndarray, chunk: int = 100000) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=getattr(torch, str(x.dtype)), device=DEV)
    for a in range(0, len(x), chunk):
        out[a: a + chunk] = torch.from_numpy(np.ascontiguousarray(x[a: a + chunk])).to(DEV)
    return out


class Sampler:
    """Draws one row of each requested identity, uniformly among its kept rows."""

    def __init__(self, rows: pd.DataFrame, x: np.ndarray, id_index: pd.Index, keep: np.ndarray):
        rows = rows[keep]
        cls = id_index.get_indexer(rows.identity)
        ok = cls >= 0
        bank_rows, cls = rows.index.to_numpy()[ok], cls[ok]
        order = np.argsort(cls, kind="stable")
        self.rows = torch.as_tensor(bank_rows[order], device=DEV)
        counts = np.bincount(cls, minlength=len(id_index))
        self.count = torch.as_tensor(counts, device=DEV)
        self.start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=DEV)
        self.host = DEV == "cuda" and x.nbytes > HOST_BANK_BYTES
        self.x = torch.from_numpy(np.ascontiguousarray(x)) if self.host else to_gpu(x)

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        r = self.rows[self.start[ids] + off]
        if self.host:
            return self.x.index_select(0, r.cpu()).to(DEV).float()
        return self.x[r].float()


def supcon(f, v, y, tau, keep=None):
    """Bidirectional multi-positive supervised contrastive loss; keep: optional (B, B) bool, negatives outside it are
    dropped."""
    logits = f @ v.T / tau
    pos = y[:, None] == y[None, :]
    if keep is not None:
        logits = logits.masked_fill(~(keep | pos), float("-inf"))
    posf = pos.float()

    def one(lg, p):
        logp = lg - torch.logsumexp(lg, dim=1, keepdim=True)
        return -((logp.masked_fill(p == 0, 0) * p).sum(1) / p.sum(1)).mean()

    return 0.5 * (one(logits, posf) + one(logits.T, posf.T))


def identity_groups(vr: pd.DataFrame, id_index: pd.Index, tcfg: dict) -> pd.Series:
    """Sampling group per identity: its source group, or a listed group (train.id_groups: {group: id file})."""
    first = vr.drop_duplicates("identity").set_index("identity").source.map(D.source_group).reindex(id_index)
    for g, f in (tcfg.get("id_groups") or {}).items():
        first[first.index.isin(set((paths.REPO / f).read_text().split()))] = g
    return first


def identity_weights(vr: pd.DataFrame, id_index: pd.Index, tcfg: dict) -> np.ndarray:
    """Sampling probability per identity: share of its group, uniform inside the group."""
    first = identity_groups(vr, id_index, tcfg)
    w = np.zeros(len(id_index))
    for g, s in tcfg["shares"].items():
        m = (first == g).to_numpy()
        if m.any() and s > 0:
            w[m] = s / m.sum()
    return w / w.sum()


def make_center(encoders: list[str], bank: D.Bank, keep: np.ndarray, n: int = 200000) -> Center:
    """Center with per-block means over a fixed sample of the training rows."""
    k = len(encoders)
    blocks = blocks_of([D.cache_dim(e) for e in encoders])
    rows = np.flatnonzero(keep)
    rows = np.sort(np.random.default_rng(0).choice(rows, size=min(n, len(rows)), replace=False))
    tot = np.zeros(bank.x.shape[1], np.float64)
    for a in range(0, len(rows), 20000):
        tot += np.asarray(bank.x[rows[a: a + 20000]], np.float32).sum(0)
    mean = tot / len(rows)
    return Center(blocks, [torch.as_tensor((mean[a:b] * np.sqrt(k)).astype(np.float32)) for a, b in blocks])


def centroids(bank: D.Bank, rows_mask: np.ndarray, cls: np.ndarray, n_id: int, width: int) -> torch.Tensor:
    """Per identity: L2 mean of the first encoder block over its training rows."""
    idx = np.flatnonzero(rows_mask)
    c = np.zeros((n_id, width), np.float64)
    for a in range(0, len(idx), 100000):
        j = idx[a: a + 100000]
        np.add.at(c, cls[j], np.asarray(bank.x[j, :width], np.float32))
    return torch.nn.functional.normalize(torch.as_tensor(c, dtype=torch.float32, device=DEV), dim=1)


def fit(cfg: dict, fbank: D.Bank, vbank: D.Bank, held: set[str], seed: int = 0, log=print):
    tcfg, mcfg = cfg["train"], cfg["model"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    fr, vr = fbank.rows.reset_index(drop=True), vbank.rows.reset_index(drop=True)
    fkeep = ~fr.identity.isin(held).to_numpy()
    vkeep = ~vr.identity.isin(held).to_numpy()
    id_index = pd.Index(sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep])))
    w = identity_weights(vr[vkeep], id_index, tcfg)
    active = int((w > 0).sum())
    fs, vs = Sampler(fr, fbank.x, id_index, fkeep), Sampler(vr, vbank.x, id_index, vkeep)
    sex = torch.as_tensor((D.identity_gender().reindex(id_index) == "m").to_numpy(), device=DEV)
    centers = (make_center(cfg["face"], fbank, fkeep), make_center(cfg["voice"], vbank, vkeep))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], mcfg, centers)
    # Dummy RNG draw: during early exploratory prototyping, an identity classification head was instantiated
    # but was not part of the model or loss. This dummy draw advances the PyTorch CPU RNG identically so
    # subsequent hard-batch draws reproduce checkpoints/model.pt bit-for-bit.
    torch.randn(len(id_index), mcfg.get("dim", 256))
    model = model.to(DEV)

    steps, stop = tcfg["steps"], tcfg.get("stop", tcfg["steps"])
    batch = min(tcfg.get("batch", 512), active)
    warm = int(tcfg.get("warmup", 200))
    wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)

    hb = tcfg.get("hard_batches", 0.0)
    if hb > 0:
        k = min(tcfg.get("hard_ids", 64), len(id_index))
        fcls, vcls = id_index.get_indexer(fr.identity), id_index.get_indexer(vr.identity)
        cf = centroids(fbank, fkeep & (fcls >= 0), fcls, len(id_index), D.cache_dim(cfg["face"][0]))
        cv = centroids(vbank, vkeep & (vcls >= 0), vcls, len(id_index), D.cache_dim(cfg["voice"][0]))
        sim = (cf @ cf.T + cv @ cv.T).masked_fill(sex[:, None] != sex[None, :], -1e4)
        nbr = sim.topk(k, dim=1).indices  # includes the anchor itself
        del sim
        per = max(1, batch // k)

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.get("lr", 1e-3), weight_decay=tcfg.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, max(1, warm)))
    tau, w_wg = mcfg.get("tau", 0.07), mcfg.get("w_wg", 0.0)
    log(f"training: {len(id_index)} identities ({active} sampled directly), batch {batch}, {stop} of {steps} steps")
    model.train()
    t0 = time.time()
    for step in range(stop):
        if hb > 0 and torch.rand(()) < hb:
            a = torch.multinomial(wt, 1)
            y = nbr[a[0]].repeat_interleave(per)
        else:
            y = torch.multinomial(wt, batch, replacement=False)
        f = model.face(fs.draw(y))
        v = model.voice(vs.draw(y))
        loss = supcon(f, v, y, tau)
        if w_wg:
            g = sex[y]
            loss = loss + w_wg * supcon(f, v, y, tau, keep=g[:, None] == g[None, :])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, stop // 4) == 0:
            log(f"  step {step + 1}/{stop} loss={float(loss):.3f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, id_index


def load_config(path=paths.CONFIG) -> dict:
    return yaml.safe_load(open(path).read())


def main() -> None:
    from fvmatch import split as SP
    from fvmatch import system as SY

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(paths.CONFIG))
    ap.add_argument("--out", default=str(paths.work() / "train" / "model.pt"))
    ap.add_argument("--holdout", action="store_true", help="leave the validation identities out (fvmatch.validate)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
    held = SP.validation_ids() if a.holdout else set()
    model, _ = fit(cfg, fbank, vbank, held, seed=cfg.get("seed", 0))
    SY.save(model, cfg, a.out, held_out=a.holdout)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
