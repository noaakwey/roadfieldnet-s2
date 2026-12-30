"""Обучение. python scripts/03_train.py --name r3 --model road --years 2024 2025 2026 --frames 5 --iters 10000"""
import sys, argparse, json, time, copy, numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
sys.path.insert(0, ".")
from s2fields.config import *; from s2fields.data import Windows; from s2fields.model import *

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--name", required=True); A("--model", default="road"); A("--years", type=int, nargs="+", default=[2026]); A("--frames", type=int, default=0)
    A("--iters", type=int, default=10000); A("--batch", type=int, default=4); A("--lr", type=float, default=2e-4); A("--ignore", default=""); A("--init", default="")
    A("--pseudo", default=""); A("--pfrac", type=float, default=.3); A("--size", type=int, default=256); A("--notopo", action="store_true"); A("--fold", type=int); A("--seed", type=int, default=0); A("--extra", nargs="*", default=[]); A("--workers", type=int, default=5); a = ap.parse_args()
    out = DATA / "runs" / a.name; out.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True; dev = DEV
    nf = len(a.years) * len(PERIODS); net = (RoadFieldNet() if a.model == "road" else PRUEStyle(nf)).to(dev)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    enc = list(net.enc.net.parameters()); ids = {id(p) for p in enc}; rest = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr / 2}, {"params": rest, "lr": a.lr}], weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 2, a.lr], total_steps=a.iters, pct_start=.05)
    ds = Windows("train", a.years, a.iters * a.batch, size=a.size, max_frames=(a.frames or None) if a.model == "road" else None, ignore=Path(a.ignore) if a.ignore else None, extra=a.extra, fold=a.fold, pseudo=a.pseudo or None, pfrac=a.pfrac)
    dl = DataLoader(ds, a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    st = out / "state.pt"; i0 = 0
    if st.exists():
        z = torch.load(st, map_location=dev); net.load_state_dict(z["net"]); ema.load_state_dict(z["ema"]); opt.load_state_dict(z["opt"]); sch.load_state_dict(z["sch"]); i0 = z["it"]; print("resume", i0, flush=True)
        ds.n = (a.iters - i0) * a.batch; torch.manual_seed(a.seed + i0)
    t = time.time(); run = 0.
    for it, (x, y) in enumerate(dl, i0 + 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, torch.bfloat16): o = net(x)
        L = loss_road(o, y, not a.notopo) if a.model == "road" else loss_prue(o, y)
        opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); run += L.detach()
        with torch.no_grad():
            k = min(.999, (it + 1) / (it + 10))
            for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - k)
        if it % 200 == 0 or it == a.iters:
            v = run.item() / ((it - i0) % 200 or 200); run = 0.; print(it, a.iters, f"loss {v:.4f}", f"{(time.time() - t) / (it - i0):.3f} s/it", f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if not np.isfinite(v): sys.exit("loss is not finite")
        if it % 1000 == 0 and it < a.iters:
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "it": it}, out / "state.tmp"); (out / "state.tmp").replace(st)
    torch.save({"model": ema.state_dict(), "args": vars(a)}, out / "last.pt"); st.unlink(missing_ok=True); print("DONE", flush=True)
