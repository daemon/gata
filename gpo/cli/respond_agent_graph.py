import argparse
import itertools
import json
import uuid

from gpo.chat import (
    Agent,
    azure_initializer,
    completion,
    rate_limit,
    retry,
)
from gpo.evaluate import StringLengthEvaluator, AgentGraphEvaluatorExecutor
from gpo.graph import AgentGraph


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
    parser.add_argument("--subject", "-s", type=str, default="a cat")
    parser.add_argument("--num-rounds", "-r", type=int, default=3)
    parser.add_argument("--output-jsonl", "-o", type=str, default="output.jsonl")
    args = parser.parse_args()
    range_iter = iter(itertools.count())
    gpt6_kwargs = dict(
        credential_type="cli",
        model="azure/gpt-6.1-sol",
        api_base="https://v-rap-m8yq621i-polandcentral.cognitiveservices.azure.com/",
        reasoning_effort="low",
        api_version="2025-04-01-preview",
        max_tokens=1000,
        temperature=1.0,
    )
    gpt5_kwargs = dict(
        credential_type="cli",
        model="azure/gpt-5.6-sol",
        api_base="https://v-rap-m8yq621i-polandcentral.cognitiveservices.azure.com/",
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

    with graph:
        graph.broadcast([{"role": "user", "content": f"Write a five-word poem about {args.subject}."}])
        # graph.broadcast([{"role": "user", "content": f"Write a concise proof of Hall's marriage theorem."}])
        responses = graph.map(lambda agent: agent.last_message_content())

        for agent, response in responses.items():
            print(f"{agent.name}: {response}")
            print()

        for round_num in range(args.num_rounds):
            print(f"Round {round_num + 1}")
            graph.propagate(lambda agent, neighbors: agent.send_all(agent.last_message_content(), neighbors))
            responses = graph.map(lambda agent: agent.completion([{"role": "user", "content": agent.inbox.format(
                instruction=f"Pick the most complicated poem that you have seen so far (including your own) and make it even more complicated while still keeping it five words long about {args.subject}. Respond with the poem only.",
                # instruction=f"Pick the most concise proof that you have seen so far (including your own) of Hall's marriage theorem and make it even more concise. Respond with the full self-contained proof only.",
            )}]))

            evaluator = AgentGraphEvaluatorExecutor([StringLengthEvaluator()])
            metric_graph = evaluator.submit(graph)
            lengths = [x.metric[StringLengthEvaluator.name].value for x in metric_graph.nodes]

            for agent, response in responses.items():
                print(f"{agent.name}: {agent.last_message_content()}")
                lengths.append(len(agent.last_message_content()))
                print()

            with open(args.output_jsonl, "a") as f:
                for agent, response in responses.items():
                    f.write(json.dumps({
                        "trial_id": trial_id,
                        "agent": agent.name,
                        "response": agent.last_message_content(),
                        "round": round_num,
                        "subject": args.subject,
                        "topology": args.topology,
                        "num_agents": args.num_agents,
                        "num_rounds": args.num_rounds,
                        "degree": args.degree,
                    }) + "\n")
            print(f"Average length: {sum(lengths) / len(lengths)}")
        
        responses = graph.map(lambda agent: agent.last_message_content())


if __name__ == "__main__":
    main()