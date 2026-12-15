"""Day 1 Reference Implementation: Payment Pair Detection.

Demonstrates the 5-step interview progression from a naive
O(n^2) brute-force check to an O(n log n) space-efficient
two-pointer scan, an O(n) hash-map lookup, and a streaming
sliding-window follow-up for time-bounded fraud detection.

All monetary values are represented in integer cents to avoid
IEEE-754 floating-point rounding bugs in financial logic.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple


def find_pair_brute_force(
    amounts_cents: List[int],
    target_cents: int,
) -> Optional[Tuple[int, int]]:
    """Find two distinct indices whose amounts sum to target.

    Time Complexity: O(n^2) worst-case across all index pairs.
    Space Complexity: O(1) auxiliary memory beyond the input.
    """
    total_items = len(amounts_cents)
    # Guard against inputs too small to form a valid pair.
    if total_items < 2:
        return None

    for first_index in range(total_items):
        first_amount = amounts_cents[first_index]
        # Start inner loop at first_index + 1 to avoid reusing
        # the same transaction twice or duplicating work.
        for second_index in range(
            first_index + 1,
            total_items,
        ):
            pair_sum = first_amount + amounts_cents[second_index]
            if pair_sum == target_cents:
                return (first_index, second_index)

    return None


def find_pair_two_pointers(
    amounts_cents: List[int],
    target_cents: int,
) -> Optional[Tuple[int, int]]:
    """Find two distinct indices using sorting and two pointers.

    Use this approach when interviewers ask to eliminate hash
    table overhead or when the input is already sorted.

    Time Complexity: O(n log n) due to sorting indexed pairs.
    Space Complexity: O(n) to preserve original indices without
    mutating the caller's list (O(1) extra if only values are
    needed and in-place sorting is permitted).
    """
    if len(amounts_cents) < 2:
        return None

    # Pair each amount with its original index so sorting does
    # not lose the transaction's original position.
    indexed = [
        (amount, index)
        for index, amount in enumerate(amounts_cents)
    ]
    indexed.sort(key=lambda entry: entry[0])

    left_pointer = 0
    right_pointer = len(indexed) - 1

    # Invariant: any valid pair must lie within
    # [left_pointer, right_pointer] because all pairs outside
    # this interval have already been proven too small or large.
    while left_pointer < right_pointer:
        left_amount, left_index = indexed[left_pointer]
        right_amount, right_index = indexed[right_pointer]
        current_sum = left_amount + right_amount

        if current_sum == target_cents:
            low_idx = min(left_index, right_index)
            high_idx = max(left_index, right_index)
            return (low_idx, high_idx)

        if current_sum < target_cents:
            left_pointer += 1
        else:
            right_pointer -= 1

    return None


def find_pair_hash_map(
    amounts_cents: List[int],
    target_cents: int,
) -> Optional[Tuple[int, int]]:
    """Find two distinct indices in a single linear pass.

    Trades O(n) auxiliary memory for O(1) expected complement
    lookups, eliminating the nested-loop bottleneck.

    Time Complexity: O(n) average-case, O(n^2) adversarial hash.
    Space Complexity: O(n) worst-case for the seen_index map.
    """
    if len(amounts_cents) < 2:
        return None

    # Maps each previously visited amount_cents -> its index.
    seen_index: Dict[int, int] = {}

    for current_index, amount in enumerate(amounts_cents):
        needed_amount = target_cents - amount
        # Check BEFORE inserting current_index so a transaction
        # can never pair with itself (e.g., 500 + 500 = 1000).
        if needed_amount in seen_index:
            return (seen_index[needed_amount], current_index)

        # Keep the earliest index if duplicate amounts arrive.
        if amount not in seen_index:
            seen_index[amount] = current_index

    return None


def find_pair_in_time_window(
    events: List[Tuple[int, int]],
    target_cents: int,
    window_seconds: int,
) -> Optional[Tuple[int, int]]:
    """Streaming follow-up: detect pair within a time window.

    Each event is (timestamp_seconds, amount_cents) in non-
    decreasing timestamp order. Returns indices (i, j) such that
    amounts sum to target_cents and timestamps differ by at most
    window_seconds.

    Time Complexity: O(n) amortized (each event enters and
    leaves the deque at most once).
    Space Complexity: O(k) where k is active events in window.
    """
    if len(events) < 2 or window_seconds < 0:
        return None

    # Queue holds active (timestamp, amount, index) tuples.
    active_queue: deque = deque()
    # Maps amount_cents -> queue of active indices for that amt.
    active_indices: Dict[int, deque] = {}

    for current_index, (timestamp, amount) in enumerate(events):
        # Evict expired transactions strictly outside the window.
        while active_queue:
            oldest_time, oldest_amt, _ = active_queue[0]
            if timestamp - oldest_time <= window_seconds:
                break
            active_queue.popleft()
            bucket = active_indices[oldest_amt]
            bucket.popleft()
            if not bucket:
                del active_indices[oldest_amt]

        needed_amount = target_cents - amount
        if needed_amount in active_indices:
            partner_index = active_indices[needed_amount][0]
            return (partner_index, current_index)

        active_queue.append((timestamp, amount, current_index))
        if amount not in active_indices:
            active_indices[amount] = deque()
        active_indices[amount].append(current_index)

    return None


def run_all_tests() -> None:
    """Verify all implementations against core and edge cases."""
    solvers = [
        find_pair_brute_force,
        find_pair_two_pointers,
        find_pair_hash_map,
    ]

    # Case 1: Standard payment fraud check ($100.00 = 10000 cents)
    sample_amounts = [2500, 4000, 6000, 1500]
    for solver in solvers:
        assert solver(sample_amounts, 10000) == (1, 2)

    # Case 2: Duplicate values summing to target (no self-pair!)
    dup_amounts = [5000, 1200, 5000]
    for solver in solvers:
        assert solver(dup_amounts, 10000) == (0, 2)

    # Case 3: Single value half of target must NOT self-pair
    single_half = [5000, 1200, 3000]
    for solver in solvers:
        assert solver(single_half, 10000) is None

    # Case 4: Empty and singleton inputs
    for solver in solvers:
        assert solver([], 1000) is None
        assert solver([1000], 1000) is None

    # Case 5: Negative refund + positive charge = 0 net target
    refund_amounts = [4500, -4500, 2000]
    for solver in solvers:
        assert solver(refund_amounts, 0) == (0, 1)

    # Case 6: No mutation of caller's original list
    original = [900, 300, 700, 100]
    snapshot = list(original)
    assert find_pair_two_pointers(original, 1000) is not None
    assert original == snapshot

    # Case 7: Streaming time-window follow-up
    stream_events = [
        (10, 4000),  # t=10s, $40.00
        (25, 3000),  # t=25s, $30.00
        (45, 6000),  # t=45s, $60.00 (t=10s expired if win=30s)
        (50, 7000),  # t=50s, $70.00 (pairs with t=25s: 25s diff)
    ]
    assert find_pair_in_time_window(
        stream_events,
        10000,
        window_seconds=30,
    ) == (1, 3)

    # Window large enough to catch (0, 2) at t=45s
    assert find_pair_in_time_window(
        stream_events,
        10000,
        window_seconds=40,
    ) == (0, 2)

    print("All Day 1 reference tests passed with 0 errors!")


if __name__ == "__main__":
    run_all_tests()