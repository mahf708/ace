import torch


class DataParallelReplacementSampler(torch.utils.data.Sampler[int]):
    """
    Samples with replacement so that data-parallel ranks draw different samples.

    Each epoch makes one global draw of ``num_replicas * len(self)`` indices from
    a generator seeded by ``seed + epoch``, and rank ``r`` takes the indices
    ``r, r + num_replicas, ...``. Every rank uses the same seed, so the ranks
    split one draw instead of repeating it, and the draw changes when
    ``set_epoch`` is called.

    Parameters:
        dataset_size: Number of samples to draw from.
        total_num_samples: Samples per epoch summed over ranks; each rank gets
            ``total_num_samples // num_replicas``.
        num_replicas: Number of data-parallel ranks.
        rank: Data-parallel rank of this process.
        seed: Seed shared by all ranks.
        without_repeats: Instead of independent draws, walk through shuffled
            passes over the dataset, epoch after epoch, so that no sample
            repeats before every sample has been used (a new shuffle each pass).
        epoch_offset: Added to the epoch before drawing. A warm-started run
            that sets it to the parent's number of epochs (same seed and
            dataset) continues the parent's sequence of draws instead of
            replaying it from the start.
    """

    def __init__(
        self,
        dataset_size: int,
        total_num_samples: int,
        num_replicas: int,
        rank: int,
        seed: int = 0,
        without_repeats: bool = False,
        epoch_offset: int = 0,
    ):
        if epoch_offset < 0:
            raise ValueError(f"epoch_offset must be >= 0, got {epoch_offset}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank {rank} must be in [0, {num_replicas})")
        if dataset_size <= 0:
            raise ValueError(f"dataset_size must be positive, got {dataset_size}")
        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = total_num_samples // num_replicas
        self.without_repeats = without_repeats
        self.epoch_offset = epoch_offset

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _pass_order(self, n_pass: int) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(self.seed + 1_000_003 * (n_pass + 1))
        return torch.randperm(self.dataset_size, generator=generator)

    def _without_repeats(self) -> torch.Tensor:
        n = self.num_samples * self.num_replicas
        first = (self.epoch + self.epoch_offset) * n  # position in the endless sequence of passes
        out, cached = [], {}
        for p in range(
            first // self.dataset_size, (first + n - 1) // self.dataset_size + 1
        ):
            cached[p] = self._pass_order(p)
            lo = max(first, p * self.dataset_size) - p * self.dataset_size
            hi = min(first + n, (p + 1) * self.dataset_size) - p * self.dataset_size
            out.append(cached[p][lo:hi])
        return torch.cat(out)

    def __iter__(self):
        if self.without_repeats:
            indices = self._without_repeats()
            return iter(indices[self.rank :: self.num_replicas].tolist())
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch + self.epoch_offset)
        indices = torch.randint(
            0,
            self.dataset_size,
            (self.num_samples * self.num_replicas,),
            generator=generator,
        )
        return iter(indices[self.rank :: self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples
