"""Permute model order within each game to balance absolute slot distribution
and reduce always-adjacent pairs. Game memberships (multisets) are preserved.

Running this script replaces all_game_commands.txt beside it with the balance
report, final assignments and launch commands. The commands are not executed.
"""

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

GAMES = {
    1:  ['A', 'A', 'B', 'B', 'C', 'C', 'D'],
    2:  ['A', 'A', 'D', 'D', 'E', 'E', 'F'],
    3:  ['A', 'A', 'F', 'F', 'G', 'G', 'H'],
    4:  ['A', 'A', 'H', 'H', 'I', 'I', 'B'],
    5:  ['B', 'B', 'D', 'D', 'F', 'F', 'C'],
    6:  ['B', 'B', 'E', 'E', 'H', 'H', 'G'],
    7:  ['B', 'B', 'G', 'G', 'I', 'I', 'A'],
    8:  ['C', 'C', 'D', 'D', 'I', 'I', 'E'],
    9:  ['C', 'C', 'E', 'E', 'G', 'G', 'F'],
    10: ['C', 'C', 'F', 'F', 'H', 'H', 'I'],
    11: ['D', 'D', 'G', 'G', 'H', 'H', 'E'],
    12: ['E', 'E', 'F', 'F', 'I', 'I', 'A'],
}

NUM_SLOTS = 7
MODELS = sorted({m for g in GAMES.values() for m in g})

MODEL_MAP = {
    'A': 'openrouter:openai/gpt-4o',
    'B': 'openrouter:anthropic/claude-haiku-4.5',
    'C': 'openrouter:anthropic/claude-sonnet-4.6:low',
    'D': 'openrouter:openai/gpt-5.4-mini',
    'E': 'openrouter:anthropic/claude-3.5-haiku',
    'F': 'openrouter:google/gemini-3-flash-preview',
    'G': 'openrouter:google/gemini-3.1-pro-preview',
    'H': 'openrouter:anthropic/claude-opus-4.7:low',
    'I': 'openrouter:openai/gpt-5.4',
}

W_BALANCE = 1.0
W_ADJ = 0.6
W_GAP_DIV = 0.25


def model_totals(games):
    c = Counter()
    for g in games.values():
        c.update(g)
    return c


def slot_counts(perm_games):
    """counts[model][slot] across all games"""
    counts = defaultdict(lambda: [0] * NUM_SLOTS)
    for g in perm_games.values():
        for slot, m in enumerate(g):
            counts[m][slot] += 1
    return counts


def adjacency_count(perm_games):
    n = 0
    for g in perm_games.values():
        for i in range(len(g) - 1):
            if g[i] == g[i + 1]:
                n += 1
    return n


def gap_distribution(perm_games):
    """For each model, distribution over gaps (pos2 - pos1) when it appears twice in a game."""
    gaps = defaultdict(Counter)
    for g in perm_games.values():
        positions = defaultdict(list)
        for i, m in enumerate(g):
            positions[m].append(i)
        for m, ps in positions.items():
            if len(ps) == 2:
                gaps[m][ps[1] - ps[0]] += 1
    return gaps


def cost(perm_games, totals):
    counts = slot_counts(perm_games)

    # 1. Balance: squared deviation of each (model, slot) from its target
    balance = 0.0
    for m in MODELS:
        target = totals[m] / NUM_SLOTS
        for s in range(NUM_SLOTS):
            balance += (counts[m][s] - target) ** 2

    # 2. Adjacency: count of adjacent same-model pairs
    adj = adjacency_count(perm_games)

    # 3. Gap diversity: penalize models whose two-copy games concentrate on one gap
    gaps = gap_distribution(perm_games)
    gap_pen = 0.0
    for m, dist in gaps.items():
        n = sum(dist.values())
        if n <= 1:
            continue
        # squared deviation from uniform over the 6 possible gaps (1..6)
        target = n / 6
        for gv in range(1, NUM_SLOTS):
            gap_pen += (dist.get(gv, 0) - target) ** 2

    return W_BALANCE * balance + W_ADJ * adj + W_GAP_DIV * gap_pen


def anneal(seed, iters=120_000, t0=2.0, t_end=0.01):
    rng = random.Random(seed)
    perm_games = {gid: list(g) for gid, g in GAMES.items()}
    for g in perm_games.values():
        rng.shuffle(g)

    totals = model_totals(GAMES)
    cur = cost(perm_games, totals)
    best = cur
    best_state = {gid: list(g) for gid, g in perm_games.items()}

    log_ratio = math.log(t_end / t0)
    for it in range(iters):
        t = t0 * math.exp(log_ratio * it / iters)
        gid = rng.choice(list(perm_games.keys()))
        g = perm_games[gid]
        i, j = rng.sample(range(NUM_SLOTS), 2)
        if g[i] == g[j]:
            continue
        g[i], g[j] = g[j], g[i]
        new = cost(perm_games, totals)
        d = new - cur
        if d <= 0 or rng.random() < math.exp(-d / max(t, 1e-9)):
            cur = new
            if cur < best:
                best = cur
                best_state = {k: list(v) for k, v in perm_games.items()}
        else:
            g[i], g[j] = g[j], g[i]

    return best, best_state


def report_pair_counts(games, output_file):
    """Report composition balance using the counting convention in combinatorics.py."""
    tally = Counter(
        tuple(sorted((first, second)))
        for game in games.values()
        for i, first in enumerate(game)
        for j, second in enumerate(game)
        if i != j
    )
    models = sorted({model for game in games.values() for model in game})

    print("\nModel-pair counts across all games (unchanged by position reordering):", file=output_file)
    print("AB and BA are combined. Each pair of distinct player positions is counted twice.", file=output_file)
    print("    " + "  ".join(models), file=output_file)
    for row_index, first in enumerate(models):
        cells = [
            "  " if col_index < row_index else f"{tally[(first, second)]:2d}"
            for col_index, second in enumerate(models)
        ]
        print(f"{first}   " + " ".join(cells), file=output_file)

    print("\nNumber of counted pairs involving each model:", file=output_file)
    print("Same-model entries (e.g. AA) contribute their count once to that model's total.", file=output_file)
    for model in models:
        count = sum(count for pair, count in tally.items() if model in pair)
        print(f"{model}: {count}", file=output_file)


def report(perm_games, output_file):
    totals = model_totals(GAMES)
    counts = slot_counts(perm_games)
    gaps = gap_distribution(perm_games)
    adj = adjacency_count(perm_games)

    print("Per-model absolute slot distribution (rows=model, cols=slot 1..7, last=total):", file=output_file)
    header = "    " + "  ".join(f"s{s+1}" for s in range(NUM_SLOTS)) + "   tot"
    print(header, file=output_file)
    for m in MODELS:
        row = "  ".join(f"{counts[m][s]:2d}" for s in range(NUM_SLOTS))
        print(f"  {m}  {row}   {totals[m]:2d}", file=output_file)

    print(f"\nAdjacent same-model pairs across all games: {adj}", file=output_file)
    print("Gap distribution per model (gap=positions difference for the two copies in a game):", file=output_file)
    for m in MODELS:
        if not gaps[m]:
            continue
        dist = ", ".join(f"gap{gv}:{gaps[m][gv]}" for gv in sorted(gaps[m]))
        print(f"  {m}: {dist}", file=output_file)

    report_pair_counts(perm_games, output_file)

    print("\nFinal games:", file=output_file)
    for gid in sorted(perm_games):
        print(f"GAME_{gid} = {perm_games[gid]}", file=output_file)


def emit_commands(perm_games, output_file):
    print("\n" + "=" * 60, file=output_file)
    print("Command-line invocations:", file=output_file)
    print("=" * 60, file=output_file)
    for gid in sorted(perm_games):
        models = [MODEL_MAP[m] for m in perm_games[gid]]
        model_lines = ",\\\n".join(models)
        cmd = (
            "nohup python ai_diplomacy/lm_game.py \\\n"
            "--max_year 1910 \\\n"
            "--num_negotiation_rounds 3 \\\n"
            "--negotiation_order_seed 42 \\\n"
            "--prompts_dir ai_diplomacy/ai_diplomacy/prompts_proposals \\\n"
            f"--models \"{model_lines}\"\\\n"
            f"> game_run_game_{gid}.log 2>&1 &"
        )
        print(f"\n# GAME_{gid}: {perm_games[gid]}", file=output_file)
        print(cmd, file=output_file)


def main():
    best_overall = (math.inf, None)
    for seed in range(8):
        c, s = anneal(seed=seed)
        if c < best_overall[0]:
            best_overall = (c, s)
    output_path = Path(__file__).resolve().with_name("all_game_commands.txt")
    with output_path.open("w", encoding="utf-8") as output_file:
        print("# Generated by balance_game_positions.py. Rerun it to regenerate this file.\n", file=output_file)
        print(f"Best cost: {best_overall[0]:.3f}\n", file=output_file)
        report(best_overall[1], output_file)
        emit_commands(best_overall[1], output_file)

    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
