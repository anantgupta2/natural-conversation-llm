"""Fine-tune Qwen3-1.7B (LoRA) as the timing-decision model, on the SAME rows the trained Laya used.

python controller/train_qwen_dec.py --out runs/qwen_dec/distill_e2 [--epochs 2] [--train data/distill/train_all_v1.jsonl]
    [--dev data/distill/dev_all_v1.jsonl]
Each row is one yes/no question (Q_REBUT / Q_DONE / Q_ADDRESSED) on Laya's state text, rendered by
controller.laya_questions.qwen_messages (the serving side uses the same function). The loss is 2-way cross-entropy
between the "Yes" and "No" logits at the first answer position (no thinking block; enable_thinking=False).
After every epoch the adapter is saved to <out>/ep<N> and scored on the dev rows exactly as controller/eval_distill.py
scores Laya (per question and source, balanced accuracy, thresholds tuned on the LLM labels) -> <out>/ep<N>/
eval_dev.json + thresholds.json. Run with the vLLM env (peft lives there): see slurm/train_qwen_dec.sbatch.
"""
import argparse, json, math, os, random, statistics, sys, time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from controller.laya_questions import qwen_messages  # noqa: E402
from controller.eval_distill import key_of, metrics  # noqa: E402

BASE = "Qwen/Qwen3-1.7B"


def encode(tok, rows, max_len):
    out = []
    for r in rows:
        q = r["meta"]["q"]
        text = tok.apply_chat_template(qwen_messages(r["state"], r["questions"][q]), add_generation_prompt=True,
                                       enable_thinking=False, tokenize=False)
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) > max_len:  # keep the end: the question's system part is at the start, so cut the state's head
            ids = ids[:64] + ids[-(max_len - 64):]
        out.append((ids, 1 if r["expected"][q] else 0))
    return out


def batches(items, bs, pad_id, shuffle, rng):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = [items[j] for j in idx[i:i + bs]]
        L = max(len(x[0]) for x in b)
        ids = torch.full((len(b), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, (x, _) in enumerate(b):  # left padding: the last position is the answer slot for every row
            ids[k, L - len(x):] = torch.tensor(x)
            att[k, L - len(x):] = 1
        yield ids, att, torch.tensor([y for _, y in b]), idx[i:i + bs]


def yes_no_logits(model, ids, att, yes_id, no_id):
    logits = model(input_ids=ids, attention_mask=att).logits[:, -1, :]
    return torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1).float()


@torch.no_grad()
def evaluate(model, dev_items, dev_rows, yes_id, no_id, pad_id, out_dir):
    model.eval()
    ps = [0.0] * len(dev_items)
    for ids, att, _, idx in batches(dev_items, 32, pad_id, False, None):
        p = torch.softmax(yes_no_logits(model, ids.cuda(), att.cuda(), yes_id, no_id), dim=1)[:, 1].tolist()
        for j, v in zip(idx, p):
            ps[j] = v
    res, th = {}, {}
    for key in sorted({key_of(r) for r in dev_rows}):
        for src in ("llm", "ami"):
            ii = [i for i, r in enumerate(dev_rows) if key_of(r) == key and r["meta"]["source"] == src]
            if not ii:
                continue
            p = [ps[i] for i in ii]; y = [dev_rows[i]["expected"][dev_rows[i]["meta"]["q"]] for i in ii]
            m = metrics(p, y, 0.5)
            if src == "llm":
                best = max((metrics(p, y, t / 100)["bal_acc"], t / 100) for t in range(5, 96))
                th[key] = best[1]
                m["tau"], m["at_tau"] = best[1], metrics(p, y, best[1])
            res[f"{key}/{src}"] = m
            print(f"{key:12s} {src}: {json.dumps(m)}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(th, open(os.path.join(out_dir, "thresholds.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(out_dir, "eval_dev.json"), "w"), indent=1)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "distill", "train_all_v1.jsonl"))
    ap.add_argument("--dev", default=os.path.join(ROOT, "data", "distill", "dev_all_v1.jsonl"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default=None,
                    help="adapter dir: no training, score it on --dev and write eval_dev.json/thresholds.json to --out")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    yes_id, no_id = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dv_rows = [json.loads(l) for l in open(a.dev)]
    if a.eval_only:  # 11-17: score an earlier adapter on another dev file (like-for-like comparison)
        from peft import PeftModel
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda(),
                                          a.eval_only)
        evaluate(model, encode(tok, dv_rows, a.max_len), dv_rows, yes_id, no_id, pad_id, a.out)
        return
    tr_rows = [json.loads(l) for l in open(a.train)]
    tr, dv = encode(tok, tr_rows, a.max_len), encode(tok, dv_rows, a.max_len)
    print(f"train {len(tr)} dev {len(dv)} yes_id {yes_id} no_id {no_id} median len "
          f"{statistics.median(len(x[0]) for x in tr)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(tr) / (a.micro_batch * a.grad_accum))
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    print("zero-shot (base model) dev:", flush=True)
    evaluate(model, dv, dv_rows, yes_id, no_id, pad_id, os.path.join(a.out, "ep0"))
    model.train()
    step, t0 = 0, time.time()
    for ep in range(1, a.epochs + 1):
        tot, n = 0.0, 0
        for k, (ids, att, y, _) in enumerate(batches(tr, a.micro_batch, pad_id, True, rng)):
            logits = yes_no_logits(model, ids.cuda(), att.cuda(), yes_id, no_id)
            loss = torch.nn.functional.cross_entropy(logits, y.cuda()) / a.grad_accum
            loss.backward()
            tot += loss.item() * a.grad_accum; n += 1
            if (k + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 100 == 0:
                    print(f"epoch {ep}/{a.epochs} step {step}/{steps} loss {tot / n:.4f} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
                    tot, n = 0.0, 0
        d = os.path.join(a.out, f"ep{ep}")
        model.save_pretrained(d)
        tok.save_pretrained(d)
        print(f"epoch {ep} saved -> {d}", flush=True)
        evaluate(model, dv, dv_rows, yes_id, no_id, pad_id, d)
    print("DONE", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
