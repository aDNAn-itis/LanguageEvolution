class StepScheduler:
    """Simple scheduler that yields integer time steps 0..n-1."""

    def __init__(self, iterations: int):
        self.iterations = iterations

    def __iter__(self):
        return iter(range(self.iterations))

