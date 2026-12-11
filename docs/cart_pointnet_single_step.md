# PointNet single-step CART

See [current architecture and objective](moxian_cart.md). The tactile encoder uses shared point features and fixed anatomical mean pooling into six groups, avoiding per-taxel attention. Overlapping measured frames are encoded once per batch. Pooling and FK retain input and parameter gradients.

Training samples detached current-policy rollout depths 0–15. Initial states and transitions have no injected joint noise. The differentiable final step uses the [contact-priority objective](cart_contact_priority.md); the prior CARD smoothness and delta-direction objective remains selectable as legacy reach. At depth zero there is no artificial smoothness edge. Held-out validation remains a 16-step autoregressive rollout, separate from full training replay.
