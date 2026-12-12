from dataclasses import dataclass, field
import uuid

import numpy as np

from ._base import Graph
from .._model import MAGModel


@dataclass(frozen=True)
class MAGNode:
    value: float
    _uuid: uuid.UUID = field(default_factory=uuid.uuid4)


type MAGGraph = Graph[MAGNode]


class MAGGraphStepper:
    def __init__(self, mag_graph: MAGGraph, mag_model: MAGModel) -> None:
        self.mag_graph = mag_graph
        self.mag_model = mag_model
        self.step_count = 0

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.mag_graph = self.mag_graph.transform(
                lambda node, neighbors: MAGNode(self.mag_model.step(node.value, [x.value for x in neighbors]), node._uuid)
            )
            self.step_count += 1

    def observe(self) -> MAGGraph:
        return self.mag_graph.transform(
            lambda node, _: MAGNode(self.mag_model.observe(node.value), node._uuid)
        )
    
    def max_observed_value(self) -> float:
        return max(node.value for node in self.observe().nodes)
    
    def max_latent_value(self) -> float:
        return max(node.value for node in self.mag_graph.nodes)
    
    def mean_observed_value(self) -> float:
        return float(np.mean(list(node.value for node in self.observe().nodes)))
    
    def mean_latent_value(self) -> float:
        return float(np.mean(list(node.value for node in self.mag_graph.nodes)))
