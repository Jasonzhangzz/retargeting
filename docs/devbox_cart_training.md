# Devbox CART operation

Canonical source: `/home/jasonzhang/retargeting` (`retargeting-cart` is an alias).
Historical run: `devbox_cart_v28_no_noise_20261127`, RTX 5090 GPU 7, fresh initialization, micro-batch 512 × 16 accumulation = 8192. Maximum budget is 1295 updates / 1000 equivalent epochs. It has zero initial and transition joint noise and no CARD teacher supervision.

Run source, launch receipt, logs and checkpoints are isolated under `/home/jasonzhang/cart-runs/<run>/`; cleaning the canonical repository does not mutate active training. Other control runs are also isolated. Their runtime snapshots and results are not repository source and are not uploaded.

W&B: https://wandb.plat.x2robot.com/x2robot/cart/runs/devbox_cart_v28_no_noise_20261127

Runtime: `/tmp/jasonzhang-cart-runtime/venv/bin/python`; recordings are under `/tmp/jasonzhang-cart-runtime/recordings`. These temporary dependencies must be restored after container replacement. Persistent checkpoints are under the run directory. Credentials stay outside Git and launch receipts.

The cleanup backup is `/home/jasonzhang/retargeting-before-cleanup-20261127.tar.gz`, outside the canonical repository. Git history is retained; obsolete learned-geometry training implementations and template duplicates have been removed from the current tree.

For a new [contact-priority run](cart_contact_priority.md), use a separate
run ID and a reference JSON listing the new prepared recording(s). Start with
a GPU preflight; it also writes the initial train open-loop report. Select
an available GPU independently (do not reuse a running GPU by default):

```sh
/tmp/jasonzhang-cart-runtime/venv/bin/python scripts/train_cart_reach_policy.py \
  --root /tmp/jasonzhang-cart-runtime --reference-config /path/to/reference.json \
  --run-id cart_contact_priority --micro-batch 8 --effective-batch 32 --preflight-only
```

For the same successful preflight, use the same arguments and replace
`--preflight-only` with `--resume` to start training.
