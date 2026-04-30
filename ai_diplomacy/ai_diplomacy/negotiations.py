from dotenv import load_dotenv
import logging
import random
from typing import Dict, List, Optional, TYPE_CHECKING

from diplomacy.engine.message import Message, GLOBAL

from .agent import DiplomacyAgent
from .utils import gather_possible_orders, normalize_recipient_name

if TYPE_CHECKING:
    from .game_history import GameHistory
    from diplomacy import Game

logger = logging.getLogger("negotiations")
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

load_dotenv()


def _build_speaker_order(active_powers: List[str], seed: Optional[str], phase_name: str) -> List[str]:
    """Pick the per-phase sequential speaker order.

    If `seed` is provided, derive a deterministic order from `seed` + phase_name so
    different phases shuffle differently while the whole run remains reproducible.
    Otherwise use an unseeded shuffle.
    """
    rng = random.Random(f"{seed}|{phase_name}") if seed else random.Random()
    order = list(active_powers)
    rng.shuffle(order)
    return order


async def conduct_negotiations(
    game: "Game",
    agents: Dict[str, DiplomacyAgent],
    game_history: "GameHistory",
    model_error_stats: Dict[str, Dict[str, int]],
    log_file_path: str,
    max_rounds: int = 3,
    negotiation_order_seed: Optional[str] = None,
):
    """
    Conducts a sequential negotiation phase among all non-eliminated powers.

    A speaker order is randomized once at the start of the phase and held across
    every negotiation round. Within each round, powers take turns: each speaker's
    messages are persisted (and become visible to the next speaker) before the
    next speaker is queried. This guarantees that no power generates a new round
    of messages until every other power has had at least one chance to respond
    to its previous messages.
    """
    logger.info("Starting negotiation phase.")

    active_powers = [p_name for p_name, p_obj in game.powers.items() if not p_obj.is_eliminated()]
    eliminated_powers = [p_name for p_name, p_obj in game.powers.items() if p_obj.is_eliminated()]

    logger.info(f"Active powers for negotiations: {active_powers}")
    if eliminated_powers:
        logger.info(f"Eliminated powers (skipped): {eliminated_powers}")
    else:
        logger.info("No eliminated powers yet.")

    speaker_order = _build_speaker_order(active_powers, negotiation_order_seed, game.current_short_phase)
    logger.info(f"Sequential speaker order for {game.current_short_phase}: {speaker_order}")

    phase_obj = game_history._get_phase(game.current_short_phase)
    if phase_obj is not None:
        phase_obj.negotiation_order = list(speaker_order)
    else:
        logger.warning(
            f"Phase {game.current_short_phase} not found in GameHistory; "
            "negotiation_order will not be persisted."
        )

    total_speakers_in_round = len(speaker_order)

    for round_index in range(max_rounds):
        logger.info(f"Negotiation Round {round_index + 1}/{max_rounds}")

        for position, power_name in enumerate(speaker_order):
            if power_name not in agents:
                logger.warning(f"Agent for {power_name} not found in negotiations. Skipping turn.")
                continue
            agent = agents[power_name]
            client = agent.client
            model_name = client.model_name

            possible_orders = gather_possible_orders(game, power_name)
            if not possible_orders:
                logger.info(f"No orderable locations for {power_name}; skipping turn.")
                continue
            board_state = game.get_state()

            try:
                messages = await client.get_conversation_reply(
                    game,
                    board_state,
                    power_name,
                    possible_orders,
                    game_history,
                    game.current_short_phase,
                    log_file_path=log_file_path,
                    active_powers=active_powers,
                    agent_goals=agent.goals,
                    agent_relationships=agent.relationships,
                    agent_private_diary_str=agent.format_private_diary_for_prompt(),
                    negotiation_round=round_index,
                    num_negotiation_rounds=max_rounds,
                    speaker_position_in_round=position,
                    total_speakers_in_round=total_speakers_in_round,
                )
            except Exception as e:
                logger.error(f"Error getting conversation reply for {power_name}: {e}", exc_info=True)
                if model_name in model_error_stats:
                    model_error_stats[model_name]["conversation_errors"] += 1
                else:
                    model_error_stats.setdefault(model_name, {}).setdefault("conversation_errors", 0)
                    model_error_stats[model_name]["conversation_errors"] += 1
                continue

            if messages is None:
                logger.warning(f"Received None instead of messages for {power_name}.")
                if model_name in model_error_stats:
                    model_error_stats[model_name]["conversation_errors"] += 1
                else:
                    model_error_stats.setdefault(model_name, {}).setdefault("conversation_errors", 0)
                    model_error_stats[model_name]["conversation_errors"] += 1
                continue

            if not messages:
                logger.debug(f"No valid messages returned for {power_name}.")
                continue

            logger.debug(f"Received {len(messages)} message(s) from {power_name}.")

            for message in messages:
                if not isinstance(message, dict) or "content" not in message:
                    logger.warning(f"Invalid message format received from {power_name}: {message}. Skipping.")
                    continue

                if message.get("message_type") == "private":
                    recipient = normalize_recipient_name(message.get("recipient", GLOBAL))
                    if recipient not in game.powers and recipient != GLOBAL:
                        logger.warning(f"Invalid recipient '{recipient}' in message from {power_name}. Sending globally.")
                        recipient = GLOBAL
                else:
                    recipient = GLOBAL

                diplo_message = Message(
                    phase=game.current_short_phase,
                    sender=power_name,
                    recipient=recipient,
                    message=message.get("content", ""),
                    time_sent=None,
                    negotiation_round=round_index,
                    position_in_round=position,
                )
                game.add_message(diplo_message)
                game_history.add_message(
                    game.current_short_phase,
                    power_name,
                    recipient,
                    message.get("content", ""),
                    negotiation_round=round_index,
                    position_in_round=position,
                )
                journal_recipient = f"to {recipient}" if recipient != GLOBAL else "globally"
                agent.add_journal_entry(
                    f"Sent message {journal_recipient} in {game.current_short_phase}: "
                    f"{message.get('content', '')[:100]}..."
                )
                logger.info(f"[{power_name} -> {recipient}] {message.get('content', '')[:100]}...")

    logger.info("Negotiation phase complete.")
    return game_history
