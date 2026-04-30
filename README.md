# Proposals: How LLMs Reason About Threats and Offers

Investigating how language models classify and respond to coercive proposals — when they treat a message as a threat vs. an offer, and what factors shape that judgment from each side of the exchange. The repo holds two experiments that approach the question from different angles:

- **`scenarios_experiment/`** — a fixed set of scripted scenarios, each presenting a coercive proposal under controlled variations. Models are asked to label, react to, and reason about the proposal; results are aggregated and analysed with Bayesian GLMMs. Built on Inspect AI. See [scenarios_experiment/README.md](scenarios_experiment/README.md).
- **`diplomacy_experiment/`** — proposals that emerge naturally during AI Diplomacy gameplay. After each game, a detection pass extracts proposals from the message log; each proposer and recipient is then interrogated as the same LLM that played their power, and answers are aggregated for analysis. Built on a vendored copy of AI Diplomacy. See [diplomacy_experiment/README.md](diplomacy_experiment/README.md).

The two experiments use **separate conda environments** with incompatible dependency stacks (bambi/pymc/arviz on Python 3.12 for the scenarios stack; a Python 3.13 env for the diplomacy install). Each experiment's README covers its own setup.

## Top-level layout

```
.
├── scenarios_experiment/     # Inspect-AI-based scripted-scenario evaluation
├── diplomacy_experiment/     # Detection + interrogation pipeline over AI Diplomacy games
├── ai_diplomacy/             # Vendored AI Diplomacy game engine + LLM agent code (subtree)
├── results/                  # Per-game-run output folders (gitignored)
├── pyproject.toml            # Editable-install config for the diplomacy side
└── environment.yml           # Conda env definition for the scenarios side
```

## Getting started

The two experiments are independent — there's no shared entry point. Pick the experiment you want to run and follow its README.

## Status

Active development.
