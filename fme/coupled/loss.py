from fme.ace.stepper.time_length_probabilities import TimeLengthProbabilities


class ComponentLossSchedule:
    """Mutable per-component schedule that tracks the current effective
    ``n_steps`` (which may change per batch when stochastic) and answers
    step-optimization queries.
    """

    def __init__(
        self,
        n_steps: TimeLengthProbabilities | int | None,
        optimize_last_step_only: bool,
        loss_weight: float,
        n_steps_limit: int,
        rng_stream: int = 0,
    ):
        """
        Parameters:
            n_steps: The component's n_steps config.
            optimize_last_step_only: Optimize only the last step of the window.
            loss_weight: Weight of this component's loss.
            n_steps_limit: Upper bound on the number of optimized steps.
            rng_stream: RNG stream of the training n_steps sampler (see
                ``TimeLengthProbabilities.with_rng_stream``). Components of
                one coupled stepper must use distinct streams, or their
                stochastic n_steps draws are comonotonic.
        """
        if isinstance(n_steps, TimeLengthProbabilities):
            # A private copy, so the draws do not depend on whether the
            # config object is shared with another component.
            self._n_steps_sampler: TimeLengthProbabilities | None = (
                n_steps.with_rng_stream(rng_stream)
            )
            self._eval_n_steps_sampler: TimeLengthProbabilities | None = (
                TimeLengthProbabilities(outcomes=list(n_steps.outcomes))
            )
            self._n_steps: float = float(n_steps.max_n_forward_steps)
        else:
            self._n_steps_sampler = None
            self._eval_n_steps_sampler = None
            self._n_steps = float("inf") if n_steps is None else float(n_steps)
        self._is_training: bool = True
        self._optimize_last_step_only = optimize_last_step_only
        self._loss_weight = loss_weight
        self._n_steps_limit = n_steps_limit

    @property
    def loss_weight(self) -> float:
        return self._loss_weight

    def sample_n_steps(self) -> None:
        sampler = (
            self._n_steps_sampler if self._is_training else self._eval_n_steps_sampler
        )
        if sampler is not None:
            self._n_steps = float(sampler.sample())

    def seed_rng(self, seed: int) -> None:
        if self._eval_n_steps_sampler is not None:
            self._eval_n_steps_sampler.seed_rng(seed)

    def set_train(self) -> None:
        self._is_training = True

    def set_eval(self) -> None:
        self._is_training = False

    def n_required_forward_steps(self) -> int:
        if self.loss_weight == 0.0:
            return 0
        return int(min(self._n_steps, self._n_steps_limit))

    def step_is_optimized(self, step: int) -> bool:
        if self.loss_weight == 0.0:
            return False
        if self._optimize_last_step_only:
            last_optimized_step = min(self._n_steps, self._n_steps_limit) - 1
            return step == last_optimized_step
        return step < self._n_steps
