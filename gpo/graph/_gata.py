from typing import Callable

from ._base import Graph


class GataGraph(Graph[float]):
    def __init__(
        self,
        *,
        num_threads: int = 1,
        
    ) -> None:
        super().__init__(num_threads=num_threads)
        self.link_function = link_function
        self.mu = mu
        self.sigma = sigma