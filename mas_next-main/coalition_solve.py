import click
import yaml
from pathlib import Path
import networkx as nx

from src.config import Config
from src.object.loading import (
    load_flight_data,
    load_airline_groups,
    load_stand_data,
    load_stand_tows,
    load_stand_priorities,
)
from src.object.dataclass import InputData
from src.cp_sat_solver.loading import (
    load_prohibited_assignments,
    load_neighbor_restrictions,
)
from src.cp_sat_solver.additional_func import fit
from src.cp_sat_solver import cp_sat_solver


def load_config(config_path: str) -> Config:
    """Load configuration from yaml file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    return Config.from_dict(config_dict)


def build_weighted_graph(flights, stands, priorities):
    """Create weighted bipartite graph of flights and stands."""
    G = nx.Graph()
    flight_nodes = {}
    stand_nodes = {}

    for i, flight in enumerate(flights):
        node = f"F{i}"
        flight_nodes[node] = flight
        G.add_node(node, kind="flight")

    for j, stand in enumerate(stands):
        node = f"S{j}"
        stand_nodes[node] = stand
        G.add_node(node, kind="stand")

    for fi, flight in enumerate(flights):
        for sj, stand in enumerate(stands):
            weight = fit(flight, stand, priorities)
            if weight > 0:
                G.add_edge(f"F{fi}", f"S{sj}", weight=weight)

    return G, flight_nodes, stand_nodes


def run_segment(segment_idx, nodes, flight_nodes, stand_nodes, priorities, airline_groups, config):
    flights = [flight_nodes[n] for n in nodes if n in flight_nodes]
    stands = [stand_nodes[n] for n in nodes if n in stand_nodes]
    if not flights or not stands:
        print(f"Segment {segment_idx}: skipped (no flights or stands)")
        return

    print(f"\nSegment {segment_idx}: {len(flights)} flights, {len(stands)} stands")

    prohibited_assignments_data = load_prohibited_assignments(
        config.static_rules_path, stands, flights
    )
    neighbor_restrictions_data = load_neighbor_restrictions(
        config.static_rules_path, flights
    )

    result = cp_sat_solver(
        len(flights),
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=config,
    )

    if result['objective_value'] is not None:
        print(f"Segment {segment_idx} status: {result['status']}, objective_value: {result['objective_value']}")
    else:
        print(f"Segment {segment_idx}: no solution")

    return result


@click.command()
@click.option("--config-file", default="config.yaml", type=click.Path(exists=True), help="Path to configuration file")
@click.option("--segments", default=2, help="Number of segments for graph partition")
def main(config_file: str, segments: int):
    config = load_config(config_file)
    config.validate()

    priorities = load_stand_priorities(config.dynamic_rules_path)
    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    flights = input_data.flights[100:200]
    stands = input_data.stands[40:140]
    airline_groups = input_data.airline_groups

    G, flight_nodes, stand_nodes = build_weighted_graph(flights, stands, priorities)

    if segments <= 1:
        communities = [set(G.nodes())]
    else:
        communities = list(nx.algorithms.community.asyn_fluidc(G, segments, weight="weight"))

    total_objective = 0
    unsolved_segments = []

    for idx, community in enumerate(communities, start=1):
        result = run_segment(idx, community, flight_nodes, stand_nodes, priorities, airline_groups, config)
        if result is None or result['objective_value'] is None:
            unsolved_segments.append(idx)
        else:
            total_objective += result['objective_value']

    print(f"\nОбщая удовлетворённость: {total_objective}")
    if unsolved_segments:
        print(f"Сегменты без решения: {unsolved_segments}")


if __name__ == "__main__":
    main()
