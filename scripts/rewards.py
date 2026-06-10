"""Reward functions for GRPO on GSM8K.

This variant keeps the baseline's useful shaping signal, but makes true
answer correctness dominate the reward. The original reward assigned format
rewards on the same scale as correctness, so the policy could improve reward
by learning tags and generic reasoning while losing numeric accuracy.

The total reward is still the sum of REWARD_FNS, but the scales are:

  1. match_format_exactly        -- weak full-template shaping, max +0.5
  2. match_format_approximately  -- weak tag-count shaping, range [-0.25,+0.5]
  3. check_answer                -- main correctness reward, max +4.0
  4. check_numbers               -- small fallback only when strict format fails
  5. length_penalty              -- mild penalty for long generic completions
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


def match_format_exactly(prompts, completions, **kwargs):
    """Weak shaping: +0.5 if the whole template parses, 0 otherwise."""
    return [
        0 if match_format.search(r) is None else 0.5
        for r in completions
    ]


def match_format_approximately(prompts, completions, **kwargs):
    """Weak shaping: reward tag presence without letting format dominate."""
    scores = []
    for response in completions:
        s = 0.0
        s += 0.1 if response.count(reasoning_start) == 1 else -0.05
        s += 0.1 if response.find(reasoning_start) == 0 else -0.05
        s += 0.1 if response.count(reasoning_end) == 1 else -0.05
        s += 0.1 if response.count(solution_start) == 1 else -0.05
        s += 0.1 if response.count(solution_end) == 1 else -0.05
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
            scores.append(0)
            continue
        number = number_pattern.search(guess)
        guess_num = number.group(0) if number is not None else guess
        scores.append(_numeric_reward(
            guess_num, true, correct=4.0, close_10=1.0, close_20=0.5,
            wrong=-1.25,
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
    """Mildly discourage long generic completions after 160 words."""
    scores = []
    for response in completions:
        n_words = len(response.split())
        scores.append(max(-1.0, -0.002 * max(0, n_words - 160)))
    return scores


REWARD_FNS = [
    match_format_exactly,
    match_format_approximately,
    check_answer,
    check_numbers,
    length_penalty,
]
