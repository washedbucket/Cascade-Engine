# Cascade adapter

A fine-tuning adapter for frozen, possibly quantized models, and the arithmetic its training and merging share. For a
frozen projection `y = x Wᵀ` it computes

```text
y = (1 + m) ⊙ (x Wᵀ) + s · (x Aᵀ) Bᵀ
```

- `m`, one value per output, rescales what the frozen weight already computes (magnitude training, as in DoRA).
- `A` and `B` form LoRA's low-rank path; `B` starts at zero and learns 4 times faster than `A` (LoRA+), and the path is
  scaled by `alpha / sqrt(rank)` (rsLoRA), so larger ranks stay stable.
- Merged, it is `W' = diag(1 + m) W + s · B A`: exactly the trained function, at the base model's speed.

Classic LoRA is `Method::Lora`. The Cascade harness trains both on CPU and GPU; this crate holds the method, the
scales, initialization, the fused forward combination, the magnitude gradient, merging and a plain reference.

```rust
use cascade_adapter::{merge_row, Method};

let scale = Method::Cascade.scale(16.0, 8);        // alpha 16, rank 8
// for each output row `o` of the weight:
// merge_row(row, o, &a, &b, Some(&m), 8, scale, 1.0);
```

Use it from another project as a Git dependency:

```toml
cascade-adapter = { git = "https://github.com/washedbucket/Cascade", package = "cascade-adapter" }
```

## License

License: BSD 3-Clause, see [LICENSE.md](../LICENSE.md). No warranty.
