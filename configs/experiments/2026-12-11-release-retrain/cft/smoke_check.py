#!/usr/bin/env python3
"""Checks after a CFT smoke (cft/make_cft_configs.py train ... --smoke, run by pool/tasks/58-cft-smoke-*.sh):

    python cft/smoke_check.py <run dir> <recipe B|C> <atm parent ckpt> <ocn parent ckpt> <out dir>

- every logged loss in <run>/metrics/metrics.jsonl is finite;
- epochs 1 and 2 were both saved (epoch 2 came from a resumed second launch: see job/starts of node-train);
- the components of <run>/training_checkpoints/ema_ckpt_0002.tar and ckpt.tar are extracted with
  scripts/coupled/create_decoupled_checkpoint.py into <out dir>/{atmosphere,ocean}.tar (the EMA ones);
- recipe B: the extracted ocean weights are bit-identical to the parent ocean's (EMA and raw); the atmosphere changed.
  recipe C: both changed.
Exit code 1 if a check fails.
"""
import json
import math
import os
import subprocess
import sys

import torch

run, recipe, atm_parent, ocn_parent, out = sys.argv[1:6]
REPO = os.environ.get("REPO_ROOT", os.environ["ACE_SRC"])  # scripts/coupled/ lives in the repo, not the frozen src
ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL", msg)


# losses
n = 0
for line in open(f"{run}/metrics/metrics.jsonl"):
    d = json.loads(line)
    for k, v in d.items():
        if "loss" in k and isinstance(v, (int, float)):
            n += 1
            if not math.isfinite(v):
                fail(f"non-finite {k}={v} at step {d.get('step')}")
print(f"losses: {n} logged values checked")
last = [json.loads(x) for x in open(f"{run}/metrics/metrics.jsonl")]
for d in last:
    keys = {k: v for k, v in d.items() if k.startswith(("train/mean/loss", "val/mean/loss", "batch_loss"))
            or k in ("train/mean/ocean/loss", "train/mean/atmosphere/loss")}
    if keys:
        print("  step", d.get("step"), {k: round(v, 5) for k, v in list(keys.items())[:6]})

tc = f"{run}/training_checkpoints"
for e in (1, 2):
    if not os.path.exists(f"{tc}/ema_ckpt_{e:04d}.tar"):
        fail(f"no ema_ckpt_{e:04d}.tar")
ck = torch.load(f"{tc}/ckpt.tar", map_location="cpu", weights_only=False)
print(f"ckpt.tar: epoch {ck.get('epoch')} num_batches_seen {ck.get('num_batches_seen')}")
if ck.get("epoch") != 2:
    fail(f"ckpt.tar epoch {ck.get('epoch')} != 2")

os.makedirs(out, exist_ok=True)
script = f"{REPO}/scripts/coupled/create_decoupled_checkpoint.py"
for src, tag in ((f"{tc}/ema_ckpt_0002.tar", ""), (f"{tc}/ckpt.tar", "-raw")):
    for comp in ("atmosphere", "ocean"):
        dst = f"{out}/{comp}{tag}.tar"
        r = subprocess.run([sys.executable, "-W", "ignore", script, "--component", comp, "--input_path", src,
                            "--output_path", dst], capture_output=True, text=True)
        if r.returncode:
            fail(f"extract {comp} from {src}: {r.stderr[-800:]}")


def module_state(path):
    return torch.load(path, map_location="cpu", weights_only=False)["stepper"]["step"]["module"]


def compare(a_path, b_path):
    a, b = module_state(a_path), module_state(b_path)
    if set(a) != set(b):
        return None, f"key sets differ ({len(set(a) ^ set(b))})"
    same, maxd = True, 0.0
    for k in a:
        if not (torch.is_tensor(a[k]) and torch.is_tensor(b[k])):
            if a[k] is not b[k] and a[k] != b[k]:
                same = False
            continue
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
            same = False
            if a[k].is_floating_point():
                maxd = max(maxd, (a[k].double() - b[k].double()).abs().max().item())
    return same, f"bit-identical={same} max|diff|={maxd:.3e} ({len(a)} tensors)"


for comp, parent in (("ocean", ocn_parent), ("atmosphere", atm_parent)):
    for tag in ("", "-raw"):
        same, msg = compare(f"{out}/{comp}{tag}.tar", parent)
        print(f"{comp}{tag} vs parent: {msg}")
        frozen = recipe == "B" and comp == "ocean"
        if same is None or (frozen and not same) or (not frozen and same):
            fail(f"{comp}{tag}: expected {'identical' if frozen else 'changed'} weights")
print("SMOKE CHECK", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
