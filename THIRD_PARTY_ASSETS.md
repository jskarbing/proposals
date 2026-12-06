# Third-party assets and research software

See the [repository licensing overview](README.md#licences) for licence scope.

## Vendored software

| Asset | Source and version | Licence and local changes |
| --- | --- | --- |
| AI Diplomacy — Good Start Labs | [Source](https://github.com/GoodStartLabs/AI_Diplomacy), imported commit `4e4aa6e946d76fa41585e8c77fcaf6ba93eada6c` | [Good Start Labs Non-Commercial License](ai_diplomacy/LICENSE). Adaptations include model clients, reasoning/caching, negotiation sequencing, memory, logging, analysis helpers and the proposals/welfare prompt sets. |
| Diplomacy engine — Philip Paquette, Steven Bocco and contributors | [Source](https://github.com/diplomacy/diplomacy); vendored version declares 1.1.2 within the AI Diplomacy import; separate engine commit unknown | [AGPL-3.0-or-later](ai_diplomacy/diplomacy/LICENSE). Local changes cover game, power, message and renderer behaviour, strings and welfare rules/map; see [modification notice](ai_diplomacy/diplomacy/MODIFICATIONS.md). |

AI Diplomacy is credited to Duffy et al., [Democratizing Diplomacy: A Harness
for Evaluating Any Large Language Model on Full-Press Diplomacy](https://arxiv.org/abs/2508.07485).
We use it for non-commercial academic study of LLMs in the Diplomacy setting.

Upstream AI Diplomacy material retains its original
[Good Start Labs Non-Commercial License](ai_diplomacy/LICENSE).
Our original contributions in `ai_diplomacy/` and `diplomacy_experiment/` are offered
under the same terms; see also [diplomacy_experiment/LICENSE](diplomacy_experiment/LICENSE).
Third-party components retain their respective licences.

The game-history reconstruction in
[`diplomacy_experiment/interrogation/interrogate_proposals.py`](diplomacy_experiment/interrogation/interrogate_proposals.py)
is adapted from `ai_diplomacy/ai_diplomacy/game_logic.py` in the AI Diplomacy
import identified above. It reconstructs history for interrogation at a selected
point in negotiations.

Bundled maps and media retain their own notices. In particular,
`ai_diplomacy/diplomacy/maps/svg/standard.svg` credits jDip, J. Fatula III and
Zach DelProposto and identifies a GPL licence without specifying its version.
`modern.svg` credits Vincent Mous and Martin Asal and requires retention of its
copyright notice. Separate terms for the bundled rules PDF and audio have not
been established here; these assets are not covered by our MIT or CC BY grant.

## Imported research software

These packages are installed as dependencies; their code is not vendored here.
Versions below identify the recorded October 2026 scenario evaluations and
4 November 2026 analyses, rather than an installation lock.

| Software | Recorded version | Licence | Reference |
| --- | --- | --- | --- |
| [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) — UK AI Security Institute | 0.3.137 (evaluation) | MIT | [Documentation](https://inspect.aisi.org.uk/) |
| [Bambi](https://github.com/bambinos/bambi) — Bambi developers | 0.15.0 | MIT | [Bambi paper](https://arxiv.org/abs/2012.10754) |
| [PyMC](https://github.com/pymc-devs/pymc) — PyMC developers | 5.28.5 | Apache-2.0, with bundled AePPL MIT material | [PyMC paper](https://peerj.com/articles/cs-1516/) |
| [ArviZ](https://github.com/arviz-devs/arviz) — ArviZ developers | 0.23.4 | Apache-2.0 | [ArviZ paper](https://doi.org/10.21105/joss.01143) |

Installation requirements are in [environment.yml](environment.yml) and
[pyproject.toml](pyproject.toml). API models are accessed under their service
terms.

The scenario solver's chain-of-thought wording follows Inspect AI's default
CoT template, with brief reasoning and JSON output instructions. We retain
[Inspect's MIT notice](LICENSES/Inspect-AI-MIT.txt) for that wording.
