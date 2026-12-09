from typing import Hashable, Iterator


class Metric[U: Hashable]:
    def __init__(
        self,
        *,
        name: str = "",
        description: str = "",
        value: U,
    ) -> None:
        self.name = name
        self.description = description
        self.value = value

    def __hash__(self) -> int:
        return hash((self.name, self.description, self.value))
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Metric):
            return False

        return (
            self.name == other.name
            and self.description == other.description
            and self.value == other.value
        )


class MultiMetric(Metric[tuple[Metric[Hashable], ...]]):
    def __init__(
        self,
        *,
        name: str = "",
        description: str = "",
        value: tuple[Metric[Hashable], ...],
    ) -> None:
        super().__init__(name=name, description=description, value=value)
        self.metric_map = {metric.name: metric for metric in value}

    def __getitem__(self, key: str) -> Metric[Hashable]:
        return self.metric_map[key]
    
    def __iter__(self) -> Iterator[Metric[Hashable]]:
        return iter(self.value)