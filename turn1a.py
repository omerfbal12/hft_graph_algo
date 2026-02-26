import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

ASSETS = ["USD", "EUR", "GBP", "BTC", "ETH"]

UPDATE_INTERVAL_SEC = 0.05
PRINT_INTERVAL_SEC = 0.6
VOLATILITY_BPS = 6.0

RANDOM_SEED = 42

EXECUTION_LATENCY_TICKS = 2
FORECAST_TICKS = 2

EWMA_ALPHA = 0.35
MOMENTUM_WEIGHT = 0.45

MIN_PROFIT_FACTOR = 1.03
SLIPPAGE_BPS_PER_HOP = 1.5


@dataclass
class Edge:
    src_idx: int
    dst_idx: int
    rate: float
    kind: str


@dataclass
class VenueConfig:
    name: str
    commission_bps: float
    transfer_fee_bps: Dict[str, float]
    price_bias_bps: float


class MarketVenue:
    def __init__(self, config: VenueConfig, assets: List[str]) -> None:
        self.config = config
        self.assets = assets
        self.rates = self._seed_rates()
        self.ewma_return = {(a, b): 0.0 for a in assets for b in assets if a != b}
        self.last_return = {(a, b): 0.0 for a in assets for b in assets if a != b}

    def _seed_rates(self) -> Dict[Tuple[str, str], float]:
        base = {
            ("USD", "EUR"): 0.92,
            ("USD", "GBP"): 0.78,
            ("USD", "BTC"): 1.0 / 63000.0,
            ("USD", "ETH"): 1.0 / 3400.0,
            ("EUR", "GBP"): 0.85,
            ("EUR", "BTC"): 1.0 / 59000.0,
            ("EUR", "ETH"): 1.0 / 3100.0,
            ("GBP", "BTC"): 1.0 / 74000.0,
            ("GBP", "ETH"): 1.0 / 3800.0,
            ("BTC", "ETH"): 18.0,
        }
        rates: Dict[Tuple[str, str], float] = {}
        bias = 1.0 + self.config.price_bias_bps / 10000.0
        for (a, b), rate in base.items():
            adjusted = rate * bias
            rates[(a, b)] = adjusted
            rates[(b, a)] = 1.0 / adjusted
        for asset in self.assets:
            rates[(asset, asset)] = 1.0
        return rates

    def update(self, rng: random.Random) -> None:
        for (a, b), rate in list(self.rates.items()):
            if a == b:
                continue
            shock = rng.gauss(0.0, VOLATILITY_BPS / 10000.0)
            new_rate = max(rate * (1.0 + shock), 1e-12)
            log_return = math.log(new_rate / rate)
            self.last_return[(a, b)] = log_return
            previous = self.ewma_return[(a, b)]
            self.ewma_return[(a, b)] = EWMA_ALPHA * log_return + (1.0 - EWMA_ALPHA) * previous
            self.rates[(a, b)] = new_rate
            if (b, a) in self.rates:
                self.rates[(b, a)] = 1.0 / new_rate

    def forecast_rate(self, pair: Tuple[str, str], ticks: int) -> float:
        spot = self.rates[pair]
        ewma = self.ewma_return[pair]
        momentum = self.last_return[pair]
        drift = ewma + MOMENTUM_WEIGHT * (momentum - ewma)
        projected = spot * math.exp(drift * ticks)
        return max(projected, 1e-12)


class Graph:
    def __init__(self, venues: List[MarketVenue], assets: List[str]) -> None:
        self.venues = venues
        self.assets = assets
        self.nodes: List[str] = []
        self.node_index: Dict[str, int] = {}
        self.edges: List[Edge] = []
        self.edge_lookup: Dict[Tuple[int, int], int] = {}
        self._build_nodes()
        self._build_edges()

    def _build_nodes(self) -> None:
        for venue in self.venues:
            for asset in self.assets:
                label = f"{venue.config.name}:{asset}"
                self.node_index[label] = len(self.nodes)
                self.nodes.append(label)

    def _build_edges(self) -> None:
        for venue in self.venues:
            prefix = f"{venue.config.name}:"
            cost_factor = 1.0 - venue.config.commission_bps / 10000.0
            for a in self.assets:
                for b in self.assets:
                    if a == b:
                        continue
                    src = self.node_index[f"{prefix}{a}"]
                    dst = self.node_index[f"{prefix}{b}"]
                    rate = venue.rates[(a, b)] * cost_factor
                    self._add_edge(src, dst, rate, "trade")

        for src_venue in self.venues:
            for dst_venue in self.venues:
                if src_venue is dst_venue:
                    continue
                src_prefix = f"{src_venue.config.name}:"
                dst_prefix = f"{dst_venue.config.name}:"
                for asset in self.assets:
                    src = self.node_index[f"{src_prefix}{asset}"]
                    dst = self.node_index[f"{dst_prefix}{asset}"]
                    fee_bps = src_venue.config.transfer_fee_bps.get(asset, 0.0)
                    rate = 1.0 - fee_bps / 10000.0
                    self._add_edge(src, dst, rate, "transfer")

    def _add_edge(self, src: int, dst: int, rate: float, kind: str) -> None:
        index = len(self.edges)
        self.edges.append(Edge(src, dst, rate, kind))
        self.edge_lookup[(src, dst)] = index

    def update_trade_edges(self) -> None:
        for venue in self.venues:
            prefix = f"{venue.config.name}:"
            cost_factor = 1.0 - venue.config.commission_bps / 10000.0
            for a in self.assets:
                for b in self.assets:
                    if a == b:
                        continue
                    src = self.node_index[f"{prefix}{a}"]
                    dst = self.node_index[f"{prefix}{b}"]
                    edge = self.edges[self.edge_lookup[(src, dst)]]
                    edge.rate = venue.rates[(a, b)] * cost_factor

    def lookup_rate(self, src: int, dst: int) -> float:
        index = self.edge_lookup.get((src, dst))
        if index is None:
            return 0.0
        return self.edges[index].rate

    def forecast_rate_lookup(self, ticks: int) -> Dict[Tuple[int, int], float]:
        forecast_rates: Dict[Tuple[int, int], float] = {}
        for venue in self.venues:
            prefix = f"{venue.config.name}:"
            cost_factor = 1.0 - venue.config.commission_bps / 10000.0
            for a in self.assets:
                for b in self.assets:
                    if a == b:
                        continue
                    src = self.node_index[f"{prefix}{a}"]
                    dst = self.node_index[f"{prefix}{b}"]
                    forecast_rates[(src, dst)] = venue.forecast_rate((a, b), ticks) * cost_factor

        for src_venue in self.venues:
            for dst_venue in self.venues:
                if src_venue is dst_venue:
                    continue
                src_prefix = f"{src_venue.config.name}:"
                dst_prefix = f"{dst_venue.config.name}:"
                for asset in self.assets:
                    src = self.node_index[f"{src_prefix}{asset}"]
                    dst = self.node_index[f"{dst_prefix}{asset}"]
                    fee_bps = src_venue.config.transfer_fee_bps.get(asset, 0.0)
                    forecast_rates[(src, dst)] = 1.0 - fee_bps / 10000.0

        return forecast_rates


class ArbitrageDetector:
    def __init__(self, node_count: int) -> None:
        self.node_count = node_count
        self.distance = [0.0] * node_count
        self.predecessor: List[Optional[int]] = [None] * node_count

    def find_negative_cycle(self, edges: List[Edge]) -> List[int]:
        for i in range(self.node_count):
            self.distance[i] = 0.0
            self.predecessor[i] = None

        for _ in range(self.node_count - 1):
            updated = False
            for edge in edges:
                weight = -math.log(edge.rate)
                if self.distance[edge.src_idx] + weight < self.distance[edge.dst_idx]:
                    self.distance[edge.dst_idx] = self.distance[edge.src_idx] + weight
                    self.predecessor[edge.dst_idx] = edge.src_idx
                    updated = True
            if not updated:
                break

        for edge in edges:
            weight = -math.log(edge.rate)
            if self.distance[edge.src_idx] + weight < self.distance[edge.dst_idx]:
                cycle = self._reconstruct_cycle(edge.dst_idx)
                if cycle:
                    return cycle
        return []

    def _reconstruct_cycle(self, start: int) -> List[int]:
        node = start
        for _ in range(self.node_count):
            node = self.predecessor[node]
            if node is None:
                return []

        cycle_start = node
        cycle = [cycle_start]
        node = self.predecessor[cycle_start]
        while node is not None and node != cycle_start:
            cycle.append(node)
            node = self.predecessor[node]

        if node != cycle_start:
            return []

        cycle.append(cycle_start)
        if len(cycle) <= 3 or cycle[0] != cycle[-1]:
            return []
        return cycle[::-1]


class ExecutionSimulator:
    def __init__(self, latency_ticks: int, forecast_ticks: int, min_profit_factor: float) -> None:
        self.latency_ticks = latency_ticks
        self.forecast_ticks = forecast_ticks
        self.min_profit_factor = min_profit_factor

    def should_execute(self, cycle: List[int], forecast_rates: Dict[Tuple[int, int], float]) -> bool:
        forecast_profit = estimate_cycle_profit(
            cycle, forecast_rates, include_slippage=True, slippage_bps=SLIPPAGE_BPS_PER_HOP
        )
        return forecast_profit >= self.min_profit_factor


def estimate_cycle_profit(
    cycle: List[int],
    rate_lookup: Dict[Tuple[int, int], float],
    include_slippage: bool,
    slippage_bps: float,
) -> float:
    if len(cycle) < 2:
        return 0.0
    value = 1.0
    for i in range(len(cycle) - 1):
        rate = rate_lookup.get((cycle[i], cycle[i + 1]), 0.0)
        if include_slippage:
            rate *= 1.0 - slippage_bps / 10000.0
        value *= rate
    return value


def format_market_snapshot(venues: List[MarketVenue]) -> str:
    lines = []
    for venue in venues:
        lines.append(f"[{venue.config.name}] commission={venue.config.commission_bps:.2f}bps")
        for asset in ASSETS:
            row = []
            for target in ASSETS:
                rate = venue.rates[(asset, target)]
                row.append(f"{rate:>10.6f}")
            lines.append(f"{asset}: " + " ".join(row))
        lines.append("")
    return "\n".join(lines).rstrip()


def simulate_latency_updates(venues: List[MarketVenue], ticks: int, rng: random.Random) -> None:
    for _ in range(ticks):
        for venue in venues:
            venue.update(rng)


def decode_cycle(cycle: List[int], nodes: List[str]) -> List[str]:
    return [nodes[idx] for idx in cycle]


def main() -> None:
    random.seed(RANDOM_SEED)
    rng = random.Random(RANDOM_SEED)

    venues = [
        MarketVenue(
            VenueConfig(
                name="ALPHA",
                commission_bps=1.5,
                transfer_fee_bps={"USD": 1.0, "EUR": 1.2, "GBP": 1.1, "BTC": 6.0, "ETH": 4.5},
                price_bias_bps=-2.0,
            ),
            ASSETS,
        ),
        MarketVenue(
            VenueConfig(
                name="BETA",
                commission_bps=2.2,
                transfer_fee_bps={"USD": 1.4, "EUR": 1.0, "GBP": 1.3, "BTC": 7.0, "ETH": 5.5},
                price_bias_bps=3.0,
            ),
            ASSETS,
        ),
        MarketVenue(
            VenueConfig(
                name="GAMMA",
                commission_bps=1.8,
                transfer_fee_bps={"USD": 0.9, "EUR": 1.1, "GBP": 1.0, "BTC": 5.5, "ETH": 4.0},
                price_bias_bps=-1.0,
            ),
            ASSETS,
        ),
    ]

    graph = Graph(venues, ASSETS)
    detector = ArbitrageDetector(len(graph.nodes))
    executor = ExecutionSimulator(EXECUTION_LATENCY_TICKS, FORECAST_TICKS, MIN_PROFIT_FACTOR)

    last_print = time.time()
    while True:
        for venue in venues:
            venue.update(rng)
        graph.update_trade_edges()

        cycle = detector.find_negative_cycle(graph.edges)

        if cycle:
            forecast_rates = graph.forecast_rate_lookup(FORECAST_TICKS)
            forecast_profit = estimate_cycle_profit(
                cycle, forecast_rates, include_slippage=True, slippage_bps=SLIPPAGE_BPS_PER_HOP
            )
            if executor.should_execute(cycle, forecast_rates):
                simulate_latency_updates(venues, EXECUTION_LATENCY_TICKS, rng)
                graph.update_trade_edges()
                realized_rates = {key: graph.lookup_rate(*key) for key in graph.edge_lookup.keys()}
                realized_profit = estimate_cycle_profit(
                    cycle, realized_rates, include_slippage=True, slippage_bps=SLIPPAGE_BPS_PER_HOP
                )
                cycle_labels = " -> ".join(decode_cycle(cycle, graph.nodes))
                print(
                    "\nEXECUTION:\n"
                    f"Cycle: {cycle_labels}\n"
                    f"Forecast profit factor ({FORECAST_TICKS} ticks): {forecast_profit:.6f}\n"
                    f"Realized profit factor (slippage+latency): {realized_profit:.6f}"
                )
            else:
                cycle_labels = " -> ".join(decode_cycle(cycle, graph.nodes))
                print(
                    "\nARBITRAGE SKIPPED (forecast below threshold):\n"
                    f"Cycle: {cycle_labels}\n"
                    f"Forecast profit factor ({FORECAST_TICKS} ticks): {forecast_profit:.6f}"
                )

        now = time.time()
        if now - last_print >= PRINT_INTERVAL_SEC:
            print("\n--- Live Multi-Venue Market Snapshot ---")
            print(format_market_snapshot(venues))
            last_print = now

        time.sleep(UPDATE_INTERVAL_SEC)


if __name__ == "__main__":
    main()
