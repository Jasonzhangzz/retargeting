# Contact-priority CART

`contact-priority` is the default training objective. It uses the same q26 policy,
lookahead and detached rollout depths 0–15. There is no noise on joints, no
unprojected delta-direction objective and no reward sampling or policy-gradient
estimator. The geometry supplies action gradients directly. Use a new run ID;
this configuration cannot resume a legacy-reach training checkpoint.

## Objective

- A tactile region selects exactly one Wuji2 link. The source pressure centroid
  is expressed in its source material chart and mapped to the corresponding
  robot palmar chart. Candidate witnesses are on actual palmar triangles,
  within 5 mm of that mapped centre in link coordinates. The centre is always
  a candidate. The search can shift the witness without changing link, and
  rejects facets facing away from the local patch. This anatomical mapping is
  not a calibrated physical taxel registration.
- For a pad witness, negative gap means the source point lies inward. Penalize
  `max(d, 0)^2 + max(-2-d, 0)^2` in mm and penalize tangential separation beyond
  1 mm at a lower weight. Use native signed distance to the owning solid link
  as an additional gap/penetration signal; the pad restriction prevents
  attracting the point to an unrelated face. Align the robot outward normal
  with the measured glove outward normal; skip unavailable normals.
- Also query **all 21 links** at confirmed active glove surface taxels and
  penalize depths over 2 mm (mean per taxel plus a worst-case term). This is
  sampled glove-to-robot penetration, not glove mesh editing, a continuous
  inter-mesh collision proof, object penetration, or robot self-collision.
- On adjacent active frames, penalize tangential drift of the source anchor
  measured in the same robot link beyond 0.5 mm. At appearance/release the
  hold term is masked out. Penalize timestamp-normalized velocities and
  accelerations of the finger joints and wrist; wrist angular motion uses
  spatial SO(3) differences. No invented pre-rollout velocity is used.
- With `q = D u`, use coordinate scales `D = (0.1 rad, 2 mm, 0.05 rad)`.
  Stack the per-pose gradients of contact distance, normal, hold,
  penetration, velocity and acceleration as rows of `J`. The training
  adjoint is `sum_rows(J) + 0.25 (I - J⁺J) grad_u L_bone`. It is computed
  with a rank-aware row basis, then pulled back into the policy. This protects
  each **scalar loss** to first order from the style direction in action
  coordinates, not each contact residual or every finite optimizer update.
  Bone loss is logged separately and is not used to select checkpoints.
- Native SDF values and normals give piecewise-exact first derivatives through
  FK. Pad witnesses and nearest features are detached between queries. The
  optional deterministic SDF trial (default weight 0.05) takes one bounded
  descent probe in the scaled action space (at most 0.025 rad for a single
  joint or 0.5 mm in translation). It supplies a detached correction only
  when contact/penetration and total primary cost decrease, without losing
  previously restored contacts or worsening maximum penetration. Use
  `--sdf-trial-weight 0` to ablate the extra query, not the SDF gradients.

## Full training replay

At initialization, update 1, every 10 updates and the final update, replay the
recorded train EMF/tactile with only the policy's own previous q26 as its
recurrent state. There is no robot feedback, noise, or per-window IK reset:
seed once per continuous segment from the first usable IK frame. Computation
chunks carry the previous two commands over their boundaries. The seed,
unavailable prefix and frames without sufficient measured lookahead are not
scored. `--open-loop-every 0` disables replay when held-out recordings exist.

Inspect `models/<run>/open_loop_{initial,latest}.json` for strict contact
recall (native SDF in `[-2,0]` mm, compatible pad gap and ≤2 mm tangential
separation), normal-aligned recall, episode coverage, dropout runs and longest
dropout, >2 mm penetration, and joint/wrist speed and acceleration p95.
The companion NPZ includes q26, timestamps, source frame indices, masks,
signed distances, selected link-local witnesses and loss terms. Compare
initial/latest reports and held-out validation; replay alone is not evidence
of generalization or stable contact on a physical robot.
