"""What the native module accepts. `_native` holds the same numbers (a test pins the two)."""

# Workers a pool may have; the thread count of an op or a block is between 1 and this.
MAX_THREADS = 64
# What the generated MoE kernel takes: its top-k selection exists for k up to this, and its
# routing tables are sized for this many experts.
MOE_MAX_TOP_K = 4
MOE_MAX_EXPERTS = 64
