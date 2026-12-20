"""
Day 3: Two Pointers, Fast/Slow & Linked List Manipulation
Software Engineering Interviews (31-Day Course) - Reference Code
"""

from typing import List, Optional, Tuple


class ListNode:
    """Singly linked list node with clean value and next link."""

    def __init__(
        self,
        val: int = 0,
        next_node: Optional["ListNode"] = None,
    ) -> None:
        self.val = val
        self.next = next_node


def build_linked_list(values: List[int]) -> Optional[ListNode]:
    """Build a singly linked list using a sentinel dummy."""
    dummy = ListNode(0)
    tail = dummy
    for value in values:
        tail.next = ListNode(value)
        tail = tail.next
    return dummy.next


def to_python_list(
    head: Optional[ListNode],
    limit: int = 100,
) -> List[int]:
    """Convert an acyclic linked list to a Python list safely."""
    result: List[int] = []
    curr = head
    while curr is not None and len(result) < limit:
        result.append(curr.val)
        curr = curr.next
    return result


def two_sum_sorted(
    nums: List[int],
    target: int,
) -> Optional[Tuple[int, int]]:
    """
    Opposite-end converging pointers on a sorted array.
    Time: O(n), Auxiliary Space: O(1).
    Invariant: Any valid pair lies inside [left, right].
    """
    left = 0
    right = len(nums) - 1
    while left < right:
        current_sum = nums[left] + nums[right]
        if current_sum == target:
            return (left, right)
        if current_sum < target:
            # Increasing left is the only way to raise the sum
            left += 1
        else:
            # Decreasing right is the only way to lower the sum
            right -= 1
    return None


def trap_rain_water(heights: List[int]) -> int:
    """
    Opposite-end two pointers with prefix/suffix max bounds.
    Time: O(n), Auxiliary Space: O(1).
    Invariant: The shorter boundary strictly determines trapped
    water at its index regardless of taller bars in the interior.
    """
    if len(heights) < 3:
        return 0
    left = 0
    right = len(heights) - 1
    left_max = heights[left]
    right_max = heights[right]
    total_water = 0

    while left < right:
        if left_max <= right_max:
            left += 1
            left_max = max(left_max, heights[left])
            total_water += left_max - heights[left]
        else:
            right -= 1
            right_max = max(right_max, heights[right])
            total_water += right_max - heights[right]
    return total_water


def deduplicate_sorted(nums: List[int]) -> int:
    """
    Same-direction read/write pointers for in-place compaction.
    Time: O(n), Auxiliary Space: O(1).
    Invariant: nums[0:write_idx] holds unique elements in order.
    """
    if not nums:
        return 0
    write_idx = 1
    for read_idx in range(1, len(nums)):
        if nums[read_idx] != nums[write_idx - 1]:
            nums[write_idx] = nums[read_idx]
            write_idx += 1
    return write_idx


def detect_cycle_entry(
    head: Optional[ListNode],
) -> Optional[ListNode]:
    """
    Floyd's Tortoise and Hare cycle detection + entry locator.
    Time: O(n), Auxiliary Space: O(1).
    Proof: At meeting point, L + d == k * C, so resetting one
    pointer to head and stepping both by 1 meets at cycle entry.
    """
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        assert slow is not None
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            # Phase 2: Find exact cycle entry node
            entry = head
            while entry is not slow:
                assert entry is not None and slow is not None
                entry = entry.next
                slow = slow.next
            return entry
    return None


def reverse_list(head: Optional[ListNode]) -> Optional[ListNode]:
    """
    Iterative three-pointer in-place linked list reversal.
    Time: O(n), Auxiliary Space: O(1).
    Invariant: prev is the head of the already-reversed prefix.
    """
    prev: Optional[ListNode] = None
    curr = head
    while curr is not None:
        next_node = curr.next
        curr.next = prev
        prev = curr
        curr = next_node
    return prev


def reorder_list(head: Optional[ListNode]) -> Optional[ListNode]:
    """
    Classic 3-pattern interview staple:
    L0 -> Ln -> L1 -> Ln-1 -> L2 -> Ln-2 ... in-place.
    Combines: (1) Fast/Slow middle, (2) Reverse, (3) Interleave.
    Time: O(n), Auxiliary Space: O(1).
    """
    if head is None or head.next is None:
        return head

    # Step 1: Find middle using fast and slow pointers
    slow = head
    fast = head
    while fast.next is not None and fast.next.next is not None:
        assert slow.next is not None
        slow = slow.next
        fast = fast.next.next

    # Step 2: Split list and reverse the second half
    second_half = reverse_list(slow.next)
    slow.next = None

    # Step 3: Interleave first half and reversed second half
    first = head
    second = second_half
    while second is not None:
        first_next = first.next
        second_next = second.next
        first.next = second
        second.next = first_next
        if first_next is None:
            break
        first = first_next
        second = second_next
    return head


def reverse_k_group(
    head: Optional[ListNode],
    group_size: int,
) -> Optional[ListNode]:
    """
    Senior/Hard: Reverse nodes in k-sized groups in-place.
    Uses a dummy node so head rewiring needs no special case.
    Time: O(n), Auxiliary Space: O(1).
    """
    if head is None or group_size <= 1:
        return head

    dummy = ListNode(0, head)
    group_prev = dummy

    while True:
        # Step 1: Verify at least group_size nodes remain
        kth_node = group_prev
        for _ in range(group_size):
            kth_node = kth_node.next
            if kth_node is None:
                return dummy.next

        group_next = kth_node.next
        # Step 2: Reverse the k nodes inside [group_start, kth_node]
        prev = group_next
        curr = group_prev.next
        while curr is not group_next:
            assert curr is not None
            next_node = curr.next
            curr.next = prev
            prev = curr
            curr = next_node

        # Step 3: Reconnect previous tail to new group head
        old_group_head = group_prev.next
        assert old_group_head is not None
        group_prev.next = kth_node
        group_prev = old_group_head


def run_tests() -> None:
    """Verify all algorithms across standard and edge cases."""
    # 1. Two Sum Sorted
    assert two_sum_sorted([2, 7, 11, 15], 9) == (0, 1)
    assert two_sum_sorted([1, 3, 4, 8, 12], 12) == (2, 3)
    assert two_sum_sorted([1, 2, 3], 10) is None
    assert two_sum_sorted([], 5) is None
    assert two_sum_sorted([5], 5) is None

    # 2. Trapping Rain Water
    bars = [0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]
    assert trap_rain_water(bars) == 6
    assert trap_rain_water([4, 2, 0, 3, 2, 5]) == 9
    assert trap_rain_water([5, 4, 3, 2, 1]) == 0
    assert trap_rain_water([1, 2]) == 0
    assert trap_rain_water([]) == 0

    # 3. Deduplicate Sorted
    arr = [1, 1, 2, 2, 2, 3, 4, 4]
    new_len = deduplicate_sorted(arr)
    assert new_len == 4 and arr[:new_len] == [1, 2, 3, 4]
    single = [9]
    assert deduplicate_sorted(single) == 1
    assert deduplicate_sorted([]) == 0

    # 4. Floyd's Cycle Entry Detection
    assert detect_cycle_entry(None) is None
    acyclic = build_linked_list([10, 20, 30, 40])
    assert detect_cycle_entry(acyclic) is None

    # Cycle entering at node index 2 (value 30)
    n1 = ListNode(10)
    n2 = ListNode(20)
    n3 = ListNode(30)
    n4 = ListNode(40)
    n5 = ListNode(50)
    n1.next = n2
    n2.next = n3
    n3.next = n4
    n4.next = n5
    n5.next = n3
    assert detect_cycle_entry(n1) is n3

    # Cycle entering at head (1-node self-loop)
    self_loop = ListNode(99)
    self_loop.next = self_loop
    assert detect_cycle_entry(self_loop) is self_loop

    # 5. Iterative Reversal
    assert reverse_list(None) is None
    one = reverse_list(build_linked_list([7]))
    assert to_python_list(one) == [7]
    rev = reverse_list(build_linked_list([1, 2, 3, 4, 5]))
    assert to_python_list(rev) == [5, 4, 3, 2, 1]

    # 6. Reorder List
    r_even = reorder_list(build_linked_list([1, 2, 3, 4]))
    assert to_python_list(r_even) == [1, 4, 2, 3]
    r_odd = reorder_list(build_linked_list([1, 2, 3, 4, 5]))
    assert to_python_list(r_odd) == [1, 5, 2, 4, 3]
    single_r = reorder_list(build_linked_list([1]))
    assert to_python_list(single_r) == [1]

    # 7. Reverse Nodes in K-Group
    kg2 = reverse_k_group(build_linked_list([1, 2, 3, 4, 5]), 2)
    assert to_python_list(kg2) == [2, 1, 4, 3, 5]
    kg3 = reverse_k_group(build_linked_list([1, 2, 3, 4, 5]), 3)
    assert to_python_list(kg3) == [3, 2, 1, 4, 5]
    kg1 = reverse_k_group(build_linked_list([1, 2, 3]), 1)
    assert to_python_list(kg1) == [1, 2, 3]

    print("ALL_TESTS_PASSED")


if __name__ == "__main__":
    run_tests()