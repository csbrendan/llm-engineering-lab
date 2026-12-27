"""Starter exercise: Distributed training. Complete the TODO before claiming results."""

def global_mean(local_sum, local_count, group=None):
    """Compute an example-weighted global metric via all-reduce of sums and counts when torch.distributed is initialized; otherwise compute locally. Return a float; raise ValueError when global count is zero. Then build torchrun DDP training and compare against single-process updates."""
    raise NotImplementedError("Complete this exercise first")
