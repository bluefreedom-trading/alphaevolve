#!/usr/bin/env python3
"""AlphaEvolve -- Island-model evolutionary search with alpha t-stat fitness.

4 islands x N candidates. Migration every 15 generations.
Fitness = alpha t-statistic (one number, no weights).

Usage:
    python -m alphaevolve.run --train-dirs data/train --test-dirs data/test --coins BTC,ETH,SOL
    python -m alphaevolve.run --generations 200 --islands 4 --island-size 12
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone

from .dsl import Condition, HybridStrategy, RuleBlock, strategy_to_text
from .evaluator import (
    compute_baseline,
    crossover,
    deep_validate_top,
    evaluate_population,
    mutate_candidate,
    precompute_trade_outcomes,
    random_candidate,
    split_by_dirs,
)
from .seeds import get_seeds


def parse_args():
    p = argparse.ArgumentParser(description="AlphaEvolve: island-model evolutionary search for trading signals")
    p.add_argument("--train-dirs", nargs="+", required=True, help="Directories containing training CSV data")
    p.add_argument("--test-dirs", nargs="+", required=True, help="Directories containing test CSV data")
    p.add_argument("--coins", required=True, help="Comma-separated coin list (e.g. BTC,ETH,SOL)")
    p.add_argument("--islands", type=int, default=4)
    p.add_argument("--island-size", type=int, default=12)
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--migration-interval", type=int, default=15)
    p.add_argument("--migration-count", type=int, default=2, help="How many top candidates migrate")
    p.add_argument("--hold-bars", type=int, default=24)
    p.add_argument("--crossover-rate", type=float, default=0.2)
    p.add_argument("--min-total-trades", type=int, default=150)
    p.add_argument("--min-trades-per-month", type=float, default=3.0)
    p.add_argument("--min-positive-months-pct", type=float, default=0.60)
    p.add_argument("--max-worst-month", type=float, default=-10.0)
    p.add_argument("--min-era-t-stat", type=float, default=0.0)
    p.add_argument("--min-era-trades", type=int, default=10)
    p.add_argument("--min-positive-eras-pct", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--fitness-mode", choices=["alpha", "conviction"], default="alpha",
                   help="alpha (v3: t-stat) or conviction (v4: min-year PnL * WR * conviction)")
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="results/alphaevolve.json")
    p.add_argument("--resume", default=None)
    return p.parse_args()


def _dict_to_block(d: dict) -> RuleBlock:
    conditions = [Condition(**c) for c in d.get("conditions", [])]
    return RuleBlock(logic=d.get("logic", "all"), conditions=conditions)


def load_hot_seeds(path: str, start_idx: int) -> list[HybridStrategy]:
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        os.remove(path)
        candidates = []
        for i, item in enumerate(data):
            s = HybridStrategy(
                name=f"hot_{start_idx + i:05d}",
                mode=item.get("mode", "directional"),
                direction=item.get("direction", "SHORT"),
                regime=_dict_to_block(item.get("regime", {"logic": "all", "conditions": []})),
                filter=_dict_to_block(item.get("filter", {"logic": "all", "conditions": []})),
                trigger=_dict_to_block(item.get("trigger", {"logic": "all", "conditions": []})),
                thesis=item.get("thesis", "hot-injected"),
            )
            candidates.append(s)
        return candidates
    except Exception as e:
        print(f"  HOT INJECT ERROR: {e}")
        return []


def select_elites(population, count):
    evaluated = [s for s in population if s.train_metrics]
    if not evaluated:
        return list(population[:count])
    ordered = sorted(evaluated, key=lambda s: s.train_metrics["fitness"], reverse=True)
    return ordered[:count]


def dedupe(population):
    seen = set()
    result = []
    for s in population:
        key = strategy_to_text(s)
        if key in seen:
            continue
        seen.add(key)
        result.append(s)
    return result


def save_checkpoint(path, generation, all_islands, config):
    # Collect top candidates across all islands
    all_candidates = []
    for island in all_islands:
        all_candidates.extend(island)
    all_candidates = [s for s in all_candidates if s.train_metrics]
    all_candidates.sort(key=lambda s: s.train_metrics["fitness"], reverse=True)
    top = all_candidates[:16]

    payload = {
        "checkpoint_time": datetime.now(timezone.utc).isoformat(),
        "generation": generation,
        "config": config,
        "leaders": [s.to_dict() for s in top],
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def format_duration(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h{m:02d}m{s:02d}s"


def init_island(rng, seeds, island_idx, island_size, next_idx):
    """Initialize one island from seeds + random."""
    pop = []
    # Distribute seeds round-robin across islands
    island_seeds = [s for i, s in enumerate(seeds) if i % 4 == island_idx]
    pop.extend(island_seeds)
    idx = next_idx
    while len(pop) < island_size:
        if rng.random() < 0.4 and island_seeds:
            parent = rng.choice(island_seeds)
            pop.append(mutate_candidate(parent, rng, idx))
        else:
            pop.append(random_candidate(rng, idx))
        idx += 1
    return pop, idx


def evolve_island(island, rng, island_size, crossover_rate, next_idx):
    """Build next generation for one island."""
    elites = select_elites(island, max(2, island_size // 4))
    parents = select_elites(island, max(4, island_size // 2))
    next_pop = list(elites)

    while len(next_pop) < island_size:
        roll = rng.random()
        if roll < crossover_rate and len(parents) >= 2:
            p1, p2 = rng.sample(parents, 2)
            child = crossover(p1, p2, rng, next_idx)
        elif roll < 0.75:
            parent = rng.choice(parents)
            child = mutate_candidate(parent, rng, next_idx)
        else:
            child = random_candidate(rng, next_idx)  # 25% random
        next_pop.append(child)
        next_idx += 1

    return next_pop, next_idx


def migrate(islands, migration_count):
    """Ring migration: each island sends top N to next island."""
    n_islands = len(islands)
    migrants = []
    for i in range(n_islands):
        top = select_elites(islands[i], migration_count)
        migrants.append(top)

    for i in range(n_islands):
        target = (i + 1) % n_islands
        # Replace worst in target with migrants from source
        islands[target].sort(key=lambda s: s.train_metrics["fitness"])
        for j, migrant in enumerate(migrants[i]):
            if j < len(islands[target]):
                islands[target][j] = migrant  # replace worst


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    coins = [c.strip() for c in args.coins.split(",") if c.strip()]
    start_time = time.time()
    total_pop = args.islands * args.island_size

    config = {
        "islands": args.islands, "island_size": args.island_size,
        "generations": args.generations, "migration_interval": args.migration_interval,
        "hold_bars": args.hold_bars, "min_total_trades": args.min_total_trades,
        "min_trades_per_month": args.min_trades_per_month,
        "min_positive_months_pct": args.min_positive_months_pct,
        "max_worst_month": args.max_worst_month, "alpha": args.alpha,
        "crossover_rate": args.crossover_rate, "seed": args.seed,
        "train_dirs": args.train_dirs, "test_dirs": args.test_dirs, "coins": coins,
        "min_era_t_stat": args.min_era_t_stat, "min_era_trades": args.min_era_trades,
        "min_positive_eras_pct": args.min_positive_eras_pct,
        "fitness_mode": args.fitness_mode,
    }
    print(f"AlphaEvolve v3 (Era-Robust) -- {datetime.now(timezone.utc).isoformat()}")
    print(f"  {args.islands} islands x {args.island_size} = {total_pop} candidates")
    print(f"  Migration every {args.migration_interval} gen, {args.migration_count} migrants")
    print(f"  Hold: {args.hold_bars}h, min trades: {args.min_total_trades}")
    if args.fitness_mode == "conviction":
        print(f"  Fitness: CONVICTION (min_year_pnl * WR_bonus * conviction_bonus)")
        print(f"  Rewards: high avg PnL, high WR, all years positive, <200 trades/year")
    else:
        print(f"  Fitness: ALPHA (alpha_t * era_breadth - 0.5*std)")
    print(f"  Era: min_era_t>={args.min_era_t_stat}, min_n>={args.min_era_trades}")

    # Load data
    print(f"\nLoading data...")
    train_data, test_data = split_by_dirs(args.train_dirs, args.test_dirs, coins)
    for label, data in [("Train", train_data), ("Test", test_data)]:
        total_bars = sum(len(rows) for rows in data.values())
        print(f"  {label}: {len(data)} coins, {total_bars:,} bars")

    # Pre-compute trade outcomes for all hold periods
    print("Pre-computing trade outcomes...")
    t0 = time.time()
    for coin in train_data:
        precompute_trade_outcomes(train_data[coin])
    for coin in test_data:
        precompute_trade_outcomes(test_data[coin])
    print(f"  Done in {time.time() - t0:.1f}s")

    # Baselines
    print("Computing baselines...")
    t0 = time.time()
    train_baseline = compute_baseline(train_data, args.hold_bars)
    test_baseline = compute_baseline(test_data, args.hold_bars)
    print(f"  Done in {time.time() - t0:.1f}s ({len(train_baseline)} train months)")

    eval_kwargs = dict(
        hold_bars=args.hold_bars, min_total_trades=args.min_total_trades,
        min_trades_per_month=args.min_trades_per_month,
        min_positive_months_pct=args.min_positive_months_pct,
        max_worst_month=args.max_worst_month, alpha_level=args.alpha,
        min_era_t_stat=args.min_era_t_stat, min_era_trades=args.min_era_trades,
        min_positive_eras_pct=args.min_positive_eras_pct,
        fitness_mode=args.fitness_mode,
    )

    # Initialize islands
    seeds = get_seeds()
    islands: list[list[HybridStrategy]] = []
    next_idx = 0
    for i in range(args.islands):
        pop, next_idx = init_island(rng, seeds, i, args.island_size, next_idx)
        islands.append(pop)
    print(f"\nInitialized {args.islands} islands x {args.island_size}")

    best_ever_fitness = -float("inf")
    best_ever_text = ""

    for gen in range(1, args.generations + 1):
        gen_start = time.time()

        # Evaluate all islands
        total_valid = 0
        for i, island in enumerate(islands):
            evaluate_population(island, train_data, attr_name="train_metrics",
                                baseline=train_baseline, **eval_kwargs)
            islands[i] = dedupe(island)
            total_valid += sum(1 for s in islands[i] if s.train_metrics.get("valid"))

        # Find global leader
        all_candidates = [s for island in islands for s in island if s.train_metrics]
        all_candidates.sort(key=lambda s: s.train_metrics["fitness"], reverse=True)
        leader = all_candidates[0] if all_candidates else None

        gen_time = time.time() - gen_start
        elapsed = time.time() - start_time

        if leader:
            tm = leader.train_metrics
            if tm["fitness"] > best_ever_fitness:
                best_ever_fitness = tm["fitness"]
                best_ever_text = strategy_to_text(leader)

            print(
                f"\ngen={gen:03d} elapsed={format_duration(elapsed)} gen_time={gen_time:.0f}s "
                f"valid={total_valid}/{total_pop}"
            )
            if args.fitness_mode == "conviction":
                print(
                    f"  LEADER: fit={tm['fitness']:+.2f} v={'Y' if tm['valid'] else 'N'} "
                    f"n={tm['n_trades']} avg={tm.get('avg_pnl',0):+.2f}% WR={tm.get('win_rate',0):.0%} "
                    f"hit={tm.get('hit_rate',0):.1%} minEra={tm.get('min_era_avg_pnl',0):+.2f}%"
                )
            else:
                print(
                    f"  LEADER: fit={tm['fitness']:+.2f} v={'Y' if tm['valid'] else 'N'} "
                    f"n={tm['n_trades']} hit={tm.get('hit_rate',0):.1%} trig={tm.get('trigger_hit_rate',0):.0%} "
                    f"at={tm.get('alpha_t_stat',0):.2f} a/trade={tm.get('alpha_mean_per_trade',0):+.3f}%"
                )
            print(f"  TEXT: {strategy_to_text(leader)}")
            if tm.get("per_era"):
                era_parts = [f"{e}:{v['alpha_t_stat']:.1f}({v['n_trades']})"
                             for e, v in sorted(tm["per_era"].items())]
                print(f"  ERAS: {' | '.join(era_parts)} breadth={tm.get('era_breadth',0):.0%}")

            # Show top 3 global
            for rank, s in enumerate(all_candidates[:3], 1):
                m = s.train_metrics
                print(
                    f"  #{rank}: fit={m['fitness']:+.2f} v={'Y' if m['valid'] else 'N'} "
                    f"n={m['n_trades']} hit={m.get('hit_rate',0):.1%} trig={m.get('trigger_hit_rate',0):.0%} "
                    f"at={m.get('alpha_t_stat',0):.2f} {strategy_to_text(s)}"
                )

        # Migration
        if gen % args.migration_interval == 0:
            migrate(islands, args.migration_count)
            print(f"  MIGRATION: {args.migration_count} candidates migrated between {args.islands} islands")

        # Checkpoint
        if gen % args.checkpoint_every == 0 or gen == args.generations:
            ckpt_path = args.output.replace(".json", f".gen{gen:04d}.json")
            save_checkpoint(ckpt_path, gen, islands, config)
            save_checkpoint(args.output, gen, islands, config)
            print(f"  CHECKPOINT: {ckpt_path}")

        # Hot-inject (distribute across islands round-robin)
        hot_seeds_path = args.output.replace(".json", ".hot_seeds.json")
        injected = load_hot_seeds(hot_seeds_path, next_idx)
        if injected:
            print(f"  HOT INJECT: {len(injected)} candidates")
            next_idx += len(injected)
            for j, s in enumerate(injected):
                islands[j % args.islands].append(s)

        # Evolve each island
        for i in range(args.islands):
            islands[i], next_idx = evolve_island(
                islands[i], rng, args.island_size, args.crossover_rate, next_idx
            )

    # Final: test evaluation
    print(f"\n{'='*60}")
    print("FINAL: Evaluating top candidates on TEST data")
    all_final = [s for island in islands for s in island if s.train_metrics]
    all_final = dedupe(all_final)
    all_final.sort(key=lambda s: s.train_metrics["fitness"], reverse=True)
    final_top = all_final[:8]

    # Deep validation: bootstrap + permutation on top candidates only
    print("Deep validation (bootstrap + permutation) on top candidates...")
    deep_validate_top(final_top, train_data, args.hold_bars, baseline=train_baseline)

    evaluate_population(final_top, test_data, attr_name="test_metrics",
                        baseline=test_baseline, **eval_kwargs)

    print(f"\n{'='*60}")
    print("RESULTS: Train vs Test")
    for rank, s in enumerate(final_top, 1):
        tr = s.train_metrics
        te = s.test_metrics
        print(f"\n#{rank}: {strategy_to_text(s)}")
        print(
            f"  TRAIN: fit={tr['fitness']:+.2f} v={'Y' if tr['valid'] else 'N'} "
            f"n={tr['n_trades']} hit={tr.get('hit_rate',0):.1%} trig={tr.get('trigger_hit_rate',0):.0%} "
            f"at={tr.get('alpha_t_stat',0):.2f} a/trade={tr.get('alpha_mean_per_trade',0):+.3f}%"
        )
        if tr.get("per_era"):
            era_parts = [f"{e}:{v['alpha_t_stat']:.1f}({v['n_trades']})"
                         for e, v in sorted(tr["per_era"].items())]
            print(f"    train eras: {' | '.join(era_parts)} breadth={tr.get('era_breadth',0):.0%}")
        print(
            f"  TEST:  fit={te['fitness']:+.2f} v={'Y' if te['valid'] else 'N'} "
            f"n={te['n_trades']} hit={te.get('hit_rate',0):.1%} trig={te.get('trigger_hit_rate',0):.0%} "
            f"at={te.get('alpha_t_stat',0):.2f} a/trade={te.get('alpha_mean_per_trade',0):+.3f}%"
        )
        if te.get("per_era"):
            era_parts = [f"{e}:{v['alpha_t_stat']:.1f}({v['n_trades']})"
                         for e, v in sorted(te["per_era"].items())]
            print(f"    test eras: {' | '.join(era_parts)} breadth={te.get('era_breadth',0):.0%}")
        if te.get("direction_stats"):
            ds = te["direction_stats"]
            print(f"  DIR: L={ds['long_n']}({ds['long_avg']:+.2f}%) S={ds['short_n']}({ds['short_avg']:+.2f}%)")

    save_checkpoint(args.output, args.generations, islands, config)
    elapsed = time.time() - start_time
    print(f"\nDone in {format_duration(elapsed)}. Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
