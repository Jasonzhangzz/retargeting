# Current CART

The maintained trainer is `scripts/train_cart_reach_policy.py`. It uses future ten measured EMF/tactile frames and the previous 20 finger angles plus six wrist coordinates. A shared tactile PointNet pools five finger groups and the palm. Attention combines these tokens with EMF and state; five finger decoders and a wrist decoder predict increments.

Training defaults to [contact priority](cart_contact_priority.md): bounded same-link semantic pad witnesses, native SDF contact/penetration gradients, contact hold, velocity and acceleration, and null-space-projected bone imitation. No CARD teacher actions or learned collision model are used. Choose `--objective legacy-reach` for the original positional and delta-direction objective.

Initial and per-step joint noise are zero. Detached rollout depths 0–15 cover recurrent states; only the final step receives gradients, without BPTT. Finger mechanical limits remain; wrist increments and pose have no hard range limit.

Default width is 384, decoder width 744, effective batch 8192, micro-batch 512, Muon+SGD, and 1000 equivalent epochs. Validation uses noise-free 16-step rollouts on held-out sessions; checkpoint selection uses the held-out primary objective. Train-only full replay reports are saved separately.

```sh
python scripts/train_cart_reach_policy.py --root /path/to/cart \
  --reference-config /path/to/reference_config.json --run-id new_run
```

The reference JSON supplies disjoint `train_ids` and `validation_ids`, `seed`, and W&B `tracking` settings. For one recording, the script accepts `"validation_ids":[]` with open-loop replay enabled and saves only the latest training checkpoint. Lower `--effective-batch` and `--micro-batch` if there are fewer than 8192 training windows; the effective batch must be divisible by micro-batch × GPU count. Recordings and robot resources are local dependencies, excluded from Git. Use `MOXIAN_QNBOT_RESOURCES` for robot assets. Existing checkpoint loading utilities retain required tensor-layout compatibility.

In the original `moxian_web` home page, open the **CART** panel and select
one or more saved training recordings from the same device, side and
calibration. Validation is optional. The training button prepares missing or
stale observations and IK and sizes a single-GPU batch using the actual
window count (minimum 16). Select the resulting model in that panel to
inspect initial/latest open-loop metrics and download JSON/NPZ. These
checkpoints are for offline evaluation; training does not replace a live
model or enable hardware control. The Web worker uses `MOXIAN_CART_PYTHON`
and that environment's visible CUDA device.

See [delta supervision](cart_delta_direction.md) and [devbox operation](devbox_cart_training.md). CARD, GeoRT and the other retargeting algorithms remain independent supported baselines.
