import argparse
import itertools
import os
import uuid

from ..chat import (
    Agent,
    azure_initializer,
    completion,
    rate_limit,
    retry,
)
from ..graph import AgentGraph, AgentGraphRunner
from ..tasks import ShortStoryTask, chain_tasks, MessagePrinter, MaxCutTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", "-n", type=int, default=5)   
    parser.add_argument(
        "--topology",
        "-t",
        type=str,
        default="complete",
        choices=["complete", "star", "ring", "mesh", "random", "single", "tree", "wheel", "circulant", "ramanujan"]
    )
    parser.add_argument("--degree", "-d", type=int, default=3)
    parser.add_argument("--num-rounds", "-r", type=int, default=3)
    args = parser.parse_args()
    range_iter = iter(itertools.count())
    gpt6_kwargs = dict(
        credential_type="cli",
        model="azure/gpt-6.1-sol",
        api_base=os.environ["AZURE_API_BASE"],
        reasoning_effort="low",
        api_version="2025-04-01-preview",
        max_tokens=1000,
        temperature=1.0,
    )
    gpt5_kwargs = dict(
        credential_type="cli",
        model="azure/gpt-5.6-sol",
        api_base=os.environ["AZURE_API_BASE"],
        reasoning_effort="none",
        api_version="2025-04-01-preview",
        max_tokens=1000,
        temperature=1.0,
    )
    trial_id = str(uuid.uuid4())

    graph = AgentGraph.construct(
        topology=args.topology,
        degree=args.degree,
        num_threads=args.num_agents,
        num_nodes=args.num_agents,
        node_factory=lambda: Agent(
            name=f"agent_{next(range_iter)}",
            completion=rate_limit(
                retry(completion(
                    initializer=azure_initializer(**gpt5_kwargs)
                )),
                max_requests=850,
                max_tokens=850000,
            ),
        )
    )
    task = MaxCutTask.generate(num_vertices=40)
    runner = AgentGraphRunner()
    future = runner.run_task(graph, chain_tasks(task, MessagePrinter()), num_rounds=args.num_rounds)
    graphs = future.result()

    for i, graph in enumerate(graphs):
        print(f"Round {i+1}:")
        for agent in graph.agents:
            print(f"{agent.name}: {agent.last_message_content()}")
        print()



if __name__ == "__main__":
    main()