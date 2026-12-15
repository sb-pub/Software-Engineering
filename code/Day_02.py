"""Day 2 Reference Implementation: Arrays, Hash Maps & Sliding Windows.

Covers the four core interview patterns for contiguous sequence
and frequency problems in clean, idiomatic Python 3:
  1. Fixed-Size Sliding Window (API Gateway throughput peak)
  2. Variable-Size Sliding Window (longest unique session stream)
  3. Prefix Sum + Hash Map (subarray sum == K with negatives)
  4. Hard Follow-Up: Minimum Covering Window (log alert slice)
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple


def max_requests_in_window(
    per_second_rates: List[int],
    window_size: int,
) -> Optional[int]:
    """Find peak total requests over any contiguous k-second window.

    Uses a fixed-size sliding window: add the entering right
    element and subtract the exiting left element in O(1) time.

    Time Complexity: O(n) single pass.
    Space Complexity: O(1) auxiliary memory.
    """
    total_seconds = len(per_second_rates)
    # Guard against invalid window sizes or insufficient data.
    if window_size <= 0 or window_size > total_seconds:
        return None

    # Build the initial window over indices [0, window_size - 1].
    window_sum = sum(per_second_rates[:window_size])
    peak_sum = window_sum

    # Slide by 1 step: add incoming right, drop outgoing left.
    for right_index in range(window_size, total_seconds):
        entering_val = per_second_rates[right_index]
        exiting_val = per_second_rates[right_index - window_size]
        window_sum += entering_val - exiting_val
        if window_sum > peak_sum:
            peak_sum = window_sum

    return peak_sum


def longest_unique_window(event_stream: str) -> int:
    """Find length of longest contiguous slice with unique keys.

    Stores the most recent index of each seen symbol so the left
    boundary can jump directly past duplicates in O(1) time.

    Time Complexity: O(n) single pass.
    Space Complexity: O(min(n, alphabet_size)) for last_seen map.
    """
    if not event_stream:
        return 0

    # Maps symbol -> most recent index where it appeared.
    last_seen: Dict[str, int] = {}
    left_index = 0
    best_length = 0

    for right_index, symbol in enumerate(event_stream):
        # Critical invariant: left_index must NEVER move backward!
        # Only jump if the prior duplicate lies inside [left, right).
        if (
            symbol in last_seen
            and last_seen[symbol] >= left_index
        ):
            left_index = last_seen[symbol] + 1

        last_seen[symbol] = right_index
        current_length = right_index - left_index + 1
        if current_length > best_length:
            best_length = current_length

    return best_length


def count_subarrays_with_sum(
    ledger_deltas: List[int],
    target_sum: int,
) -> int:
    """Count contiguous subarrays summing to target_sum.

    Works even when ledger_deltas contains negative refunds or
    zeros—cases where a two-pointer sliding window fails because
    prefix sums are no longer monotonic.

    Invariant: sum(i..j) == target_sum iff
               prefix[j] - prefix[i - 1] == target_sum
               <=> prefix[i - 1] == prefix[j] - target_sum.

    Time Complexity: O(n) average-case single pass.
    Space Complexity: O(n) worst-case for prefix_freq map.
    """
    # Seed {0: 1} to represent the empty prefix before index 0,
    # allowing subarrays starting at index 0 to match target_sum.
    prefix_freq: Dict[int, int] = {0: 1}
    running_sum = 0
    match_total = 0

    for delta in ledger_deltas:
        running_sum += delta
        needed_prefix = running_sum - target_sum
        # Query BEFORE incrementing current running_sum so we
        # never match an empty subarray when target_sum == 0.
        if needed_prefix in prefix_freq:
            match_total += prefix_freq[needed_prefix]

        prefix_freq[running_sum] = (
            prefix_freq.get(running_sum, 0) + 1
        )

    return match_total


def min_covering_window(
    log_tokens: List[str],
    required_tags: List[str],
) -> Optional[Tuple[int, int]]:
    """Hard follow-up: shortest slice containing all required tags.

    Returns inclusive (start_index, end_index) of the minimum
    contiguous slice in log_tokens that contains every tag in
    required_tags (respecting multiplicities), or None if absent.

    Time Complexity: O(n + m) amortized (each index is visited
    at most twice: once by right_index, once by left_index).
    Space Complexity: O(u) where u is unique required tags.
    """
    if not log_tokens or not required_tags:
        return None

    needed_freq = Counter(required_tags)
    required_unique = len(needed_freq)
    window_freq: Dict[str, int] = {}
    formed_unique = 0

    left_index = 0
    best_span: Optional[Tuple[int, int]] = None
    best_len = len(log_tokens) + 1

    for right_index, token in enumerate(log_tokens):
        if token in needed_freq:
            window_freq[token] = window_freq.get(token, 0) + 1
            if window_freq[token] == needed_freq[token]:
                formed_unique += 1

        # Once all required multiplicities are met, shrink from
        # the left to find the tightest valid slice ending here.
        while formed_unique == required_unique:
            span_len = right_index - left_index + 1
            if span_len < best_len:
                best_len = span_len
                best_span = (left_index, right_index)

            left_token = log_tokens[left_index]
            if left_token in needed_freq:
                window_freq[left_token] -= 1
                if (
                    window_freq[left_token]
                    < needed_freq[left_token]
                ):
                    formed_unique -= 1
            left_index += 1

    return best_span


def run_all_tests() -> None:
    """Verify all Day 2 reference implementations and edge cases."""
    # 1. Fixed-Size Sliding Window tests
    rates = [120, 340, 210, 500, 180]
    assert max_requests_in_window(rates, 3) == 1050
    assert max_requests_in_window([10, 20], 3) is None
    assert max_requests_in_window([], 1) is None
    assert max_requests_in_window([-5, -2, -8, -1], 2) == -7

    # 2. Variable-Size Sliding Window (unique symbols) tests
    # "abba" specifically tests that left_index never jumps back!
    assert longest_unique_window("abba") == 2
    assert longest_unique_window("abcabcbb") == 3
    assert longest_unique_window("aaaaa") == 1
    assert longest_unique_window("") == 0

    # 3. Prefix Sum + Hash Map tests (negatives & zero target!)
    deltas = [3, 4, -7, 1, 3, 3, 1, -4]
    assert count_subarrays_with_sum(deltas, 7) == 4
    assert count_subarrays_with_sum([0, 0, 0], 0) == 6
    assert count_subarrays_with_sum([5], 5) == 1
    assert count_subarrays_with_sum([], 0) == 0

    # 4. Hard Follow-Up: Minimum Covering Window tests
    logs = ["auth", "db", "cache", "pay", "auth", "db", "pay"]
    assert min_covering_window(logs, ["auth", "pay"]) == (3, 4)
    assert min_covering_window(logs, ["pay", "pay"]) == (3, 6)
    assert min_covering_window(logs, ["missing"]) is None
    assert min_covering_window([], ["auth"]) is None

    print("All Day 2 reference tests passed with 0 errors!")


if __name__ == "__main__":
    run_all_tests()