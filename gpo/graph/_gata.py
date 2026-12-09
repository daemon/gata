from dataclasses import dataclass, field
import uuid

import numpy as np

from ._base import Graph
from .._model import GataModel


@dataclass(frozen=True)
class GataNode:
    value: float
    _uuid: uuid.UUID = field(default_factory=uuid.uuid4)


type GataGraph = Graph[GataNode]


class GataGraphStepper:
    def __init__(self, gata_graph: GataGraph, gata_model: GataModel) -> None:
        self.gata_graph = gata_graph
        self.gata_model = gata_model
        self.step_count = 0

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.gata_graph = self.gata_graph.transform(
                lambda node, neighbors: GataNode(self.gata_model.step(node.value, [x.value for x in neighbors]), node._uuid)
            )
            self.step_count += 1

    def observe(self) -> GataGraph:
        return self.gata_graph.transform(
            lambda node, _: GataNode(self.gata_model.observe(node.value), node._uuid)
        )
    
    def max_observed_value(self) -> float:
        return max(node.value for node in self.observe().nodes)
    
    def max_latent_value(self) -> float:
        return max(node.value for node in self.gata_graph.nodes)
    
    def mean_observed_value(self) -> float:
        return float(np.mean(list(node.value for node in self.observe().nodes)))
    
    def mean_latent_value(self) -> float:
        return float(np.mean(list(node.value for node in self.gata_graph.nodes)))
