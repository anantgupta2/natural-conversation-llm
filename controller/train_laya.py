"""Phase 2: fine-tune Laya on controller rows (wraps laya.train.finetune; calibration is built in).

Usage: python controller/train_laya.py --train data/splits/train.jsonl --dev data/splits/dev.jsonl \
          --out runs/laya/<name> [--lr 2.5e-5] [--loss rlcd|soft-ce] [--epochs 4] [--seed 0] [--max-rows N]
Writes <out>/summary.json next to the checkpoint (loadable with laya.load(<out>)).
"""
import argparse, json, os, sys, tempfile, time


def strip_meta(src, dst, max_rows=0):
    n = 0
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            r = json.loads(line)
            g.write(json.dumps({k: r[k] for k in ("state", "questions", "expected")}) + "\n")
            n += 1
            if max_rows and n >= max_rows:
                break
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="convaiinnovations/laya")
    ap.add_argument("--lr", type=float, default=2.5e-5); ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--loss", default="rlcd"); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8); ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    from laya.train import TrainConfig, finetune
    import laya.train as lt
    _save, n_epoch = lt.save_checkpoint, [0]

    def save_keep_epochs(model, tok, cfg, path):  # laya overwrites checkpoint_latest each epoch: keep a copy of each
        _save(model, tok, cfg, path)
        if os.path.basename(path.rstrip("/")) == "checkpoint_latest":
            n_epoch[0] += 1
            _save(model, tok, cfg, os.path.join(os.path.dirname(path), f"checkpoint_ep{n_epoch[0]}"))
    lt.save_checkpoint = save_keep_epochs
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=a.out)
    tr, dv = os.path.join(tmp, "train.jsonl"), os.path.join(tmp, "dev.jsonl")
    ntr, ndv = strip_meta(a.train, tr, a.max_rows), strip_meta(a.dev, dv, a.max_rows)
    cfg = TrainConfig(epochs=a.epochs, micro_batch=a.micro_batch, grad_accum=a.grad_accum, encoder_lr=a.lr,
                      head_lr=a.head_lr, loss=a.loss, seed=a.seed, shuffle_options=("choice",), eval_data=dv)
    t0 = time.time()
    summary = finetune(tr, a.base, a.out, cfg, device=a.device)
    summary = dict(summary) if isinstance(summary, dict) else {"summary": str(summary)}
    summary.update(args=vars(a), train_rows=ntr, dev_rows=ndv, wall_s=round(time.time() - t0, 1))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in summary if k not in ("args",)}, default=str)[:3000])


if __name__ == "__main__":
    main()
