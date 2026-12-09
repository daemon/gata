from collections import defaultdict
import argparse
import json

import joblib
import numpy as np
from tqdm import trange

from gpo.link_functions import get_all_link_function_names
from gpo.graph import Graph, GataNode, GataGraphStepper, GraphTopology
from gpo import GataModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", "-n", type=int, default=5)   
    parser.add_argument(
        "--topology",
        "-t",
        type=str,
        default="complete",
        choices=list(GraphTopology),
    )
    parser.add_argument("--degree", "-d", type=int, default=3)
    parser.add_argument("--num-rounds", "-r", type=int, default=3)
    parser.add_argument("--num-samples", "-s", type=int, default=100)
    parser.add_argument("--link-function", "-l", type=str, default="identity", choices=get_all_link_function_names())
    parser.add_argument("--num-jobs", "-j", type=int, default=12)
    parser.add_argument("--num-edges", "-e", type=int, default=None)
    parser.add_argument("--theta", "-th", type=float, nargs="+", default=None)
    args = parser.parse_args()

    all_round_results = defaultdict(list)
    
    def run_sample():
        gata_graph = Graph.construct(
            topology=args.topology,
            degree=args.degree,
            num_threads=args.num_agents,
            num_nodes=args.num_agents,
            node_factory=lambda: GataNode(0),
            num_edges=args.num_edges,
        )
        theta = tuple(args.theta) if args.theta is not None else None
        gata_model = GataModel(link_function=args.link_function, theta=theta)
        stepper = GataGraphStepper(gata_graph, gata_model)
        round_results = {}

        for _ in range(args.num_rounds):
            stepper.step()
            round_results[stepper.step_count] = {
                "mean_observed": stepper.mean_observed_value(),
                "mean_latent": stepper.mean_latent_value(),
                "max_observed": stepper.max_observed_value(),
                "max_latent": stepper.max_latent_value(),
            }
        
        return round_results
    
    for result_dict in joblib.Parallel(n_jobs=args.num_jobs)(joblib.delayed(run_sample)() for _ in trange(args.num_samples)):
        for step, result in result_dict.items():
            all_round_results[step].append(result)
    
    for step, results in all_round_results.items():
        print(json.dumps({
            "step": step,
            "link_function": args.link_function,
            "theta": args.theta,
            "topology": args.topology,
            "degree": args.degree,
            "num_agents": args.num_agents,
            "num_edges": args.num_edges,
            "mean_observed": np.mean([result["mean_observed"] for result in results]),
            "mean_latent": np.mean([result["mean_latent"] for result in results]),
            "max_observed": np.max([result["max_observed"] for result in results]),
            "max_latent": np.max([result["max_latent"] for result in results]),
        }))

if __name__ == "__main__":
    main()
