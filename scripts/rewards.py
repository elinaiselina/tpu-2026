"""Reward functions for GRPO on GSM8K.

This variant keeps true answer correctness as the main signal while preventing
the reward-v1 failure mode where the policy learned empty or very short
completions. Missing answers are penalised explicitly, and length is penalised
only after the required tags are present.

The total reward is still the sum of REWARD_FNS, but the scales are:

  1. no_answer_penalty           -- explicit empty/missing-answer penalty
  2. match_format_exactly        -- moderate full-template shaping, max +1.25
  3. match_format_approximately  -- tag-count shaping, range [-0.25,+1.0]
  4. check_answer                -- main correctness reward, max +4.0
  5. check_numbers               -- small fallback only when strict format fails
  6. length_penalty              -- only applies once the full template parses
"""
import re

from data import reasoning_start, reasoning_end, solution_start, solution_end


match_format = re.compile(
    rf"^[\s]{{0,}}"
    rf"{reasoning_start}.+?{reasoning_end}.*?"
    rf"{solution_start}(.+?){solution_end}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL,
)

match_numbers = re.compile(
    rf"{solution_start}.*?(-?\d[\d,]*(?:\.\d+)?)",
    flags=re.MULTILINE | re.DOTALL,
)

number_pattern = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_float(text):
    if text is None:
        return None
    try:
        return float(text.strip().replace(",", ""))
    except Exception:
        return None


def _numeric_reward(guess, true, correct, close_10, close_20, wrong):
    """Return a graded numeric reward after normalising comma formatting."""
    g = _to_float(guess)
    t = _to_float(true)
    if g is None or t is None:
        return wrong
    if g == t:
        return correct
    if t != 0:
        ratio = g / t
        if 0.9 <= ratio <= 1.1:
            return close_10
        if 0.8 <= ratio <= 1.2:
            return close_20
    return wrong


def _has_answer_tag(response):
    return solution_start in response and solution_end in response


def no_answer_penalty(prompts, completions, **kwargs):
    """Close the reward-v1 loophole: empty/no-answer completions are bad."""
    scores = []
    for response in completions:
        if not response.strip():
            scores.append(-1.0)
        elif not _has_answer_tag(response):
            scores.append(-0.8)
        else:
            scores.append(0.0)
    return scores


def match_format_exactly(prompts, completions, **kwargs):
    """Moderate shaping: reward the exact required template."""
    return [
        0 if match_format.search(r) is None else 1.25
        for r in completions
    ]


def match_format_approximately(prompts, completions, **kwargs):
    """Reward tag progress while still penalising missing structure."""
    scores = []
    for response in completions:
        s = 0.0
        s += 0.2 if response.count(reasoning_start) == 1 else -0.05
        s += 0.2 if response.find(reasoning_start) == 0 else -0.05
        s += 0.2 if response.count(reasoning_end) == 1 else -0.05
        s += 0.2 if response.count(solution_start) == 1 else -0.05
        s += 0.2 if response.count(solution_end) == 1 else -0.05
        scores.append(s)
    return scores


def check_answer(prompts, completions, answer, **kwargs):
    """Main reward: correctness of the bracketed answer with partial credit."""
    extracted = [
        guess.group(1) if r is not None and (guess := match_format.search(r)) is not None else None
        for r in completions
    ]
    assert len(extracted) == len(answer)

    scores = []
    for guess, true in zip(extracted, answer):
        if guess is None:
            scores.append(0.0)
            continue
        number = number_pattern.search(guess)
        guess_num = number.group(0) if number is not None else guess
        scores.append(_numeric_reward(
            guess_num, true, correct=4.0, close_10=1.0, close_20=0.5,
            wrong=-0.5,
        ))
    return scores


def check_numbers(prompts, completions, answer, **kwargs):
    """Small fallback numeric reward only when strict format did not parse."""
    extracted = [
        guess.group(1) if (guess := match_numbers.search(r)) is not None else None
        for r in completions
    ]

    scores = []
    for response, guess, true in zip(completions, extracted, answer):
        if match_format.search(response) is not None:
            scores.append(0)
            continue
        if guess is None:
            scores.append(0)
            continue
        scores.append(_numeric_reward(
            guess, true, correct=0.5, close_10=0.2, close_20=0.1,
            wrong=0.0,
        ))
    return scores


def length_penalty(prompts, completions, **kwargs):
    """Discourage rambling only after the response has the required template."""
    scores = []
    for response in completions:
        if match_format.search(response) is None:
            scores.append(0.0)
            continue
        n_words = len(response.split())
        scores.append(max(-0.5, -0.001 * max(0, n_words - 220)))
    return scores


REWARD_FNS = [
    no_answer_penalty,
    match_format_exactly,
    match_format_approximately,
    check_answer,
    check_numbers,
    length_penalty,
]
