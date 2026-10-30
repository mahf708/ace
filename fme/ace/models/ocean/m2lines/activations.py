import torch


class CappedGELU(torch.nn.Module):
    """
    Implements a GeLU with capped maximum value.
    """

    def __init__(self, cap_value: float = 1.0, **kwargs):
        """
        :param cap_value: float: value at which to clip activation
        :param kwargs: passed to torch.nn.LeadyReLU
        """
        super().__init__()
        self.add_module("gelu", torch.nn.GELU(**kwargs))
        # self.cap = torch.tensor(cap_value, dtype=torch.float32)
        self.register_buffer("cap", torch.tensor(cap_value, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor):
        x = self.gelu(inputs)
        # clamp on the 0-d buffer: no .item() graph break, bound is cast to x.dtype
        # clone: clamp saves `max` for backward, and DDP (broadcast_buffers=True)
        # rewrites buffers in place before every forward, so a multi-step rollout
        # would otherwise fail backward with a version-counter error.
        x = torch.clamp(x, max=self.cap.clone())
        return x
