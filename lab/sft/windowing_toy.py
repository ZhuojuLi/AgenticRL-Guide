"""Minimal reproducible CPU demo of long-trajectory atomic transaction windowing.

Proves two hard SFT invariants for multi-turn tool-use trajectories exceeding the
context window budget:
1. 100% supervised-token conservation (`each supervisable token counted exactly once`)
   via overlapping context-only prefixes (`loss_mask = 0`), while preserving native
   `loss_mask = 0` on prompt/tool spans and masked error turns.
2. Zero broken `tool_call <-> tool_receipt` pairs across all windows (including
   parallel multi-tool calls and oversized tool outputs), contrasted against naive
   fixed-token chunking and message-boundary overlap without prefix masking.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Literal, Sequence

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class TurnMessage:
    msg_idx: int
    role: Role
    token_positions: tuple[int, ...]
    supervisable: bool
    tool_call_ids: tuple[str, ...] = ()
    receipt_for_call_id: str | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.token_positions)


@dataclass(frozen=True)
class TransactionUnit:
    unit_idx: int
    messages: tuple[TurnMessage, ...]

    @property
    def num_tokens(self) -> int:
        return sum(m.num_tokens for m in self.messages)


@dataclass(frozen=True)
class TrajectoryWindow:
    window_idx: int
    token_positions: tuple[int, ...]
    loss_mask: tuple[int, ...]
    msg_slices: tuple[tuple[int, int, int], ...]  # (msg_idx, num_present_tokens, full_msg_tokens)


@dataclass(frozen=True)
class WindowAuditReport:
    strategy: str
    num_trajectories: int
    num_windows: int
    total_supervisable_tokens: int
    supervised_once_tokens: int
    dropped_tokens: int
    duplicated_tokens: int
    exact_once_rate: float
    supervision_mass_ratio: float
    broken_tool_pairs: int
    native_mask_violations: int


def group_atomic_transactions(messages: Sequence[TurnMessage]) -> list[TransactionUnit]:
    """Group messages so every assistant tool call stays bound to all its tool receipts."""
    units: list[TransactionUnit] = []
    n = len(messages)
    idx = 0
    while idx < n:
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_call_ids:
            expected = set(msg.tool_call_ids)
            grouped = [msg]
            j = idx + 1
            seen: set[str] = set()
            while j < n and messages[j].role == "tool":
                rec_id = messages[j].receipt_for_call_id
                if rec_id not in expected:
                    break
                grouped.append(messages[j])
                seen.add(rec_id)
                j += 1
            if seen != expected:
                missing = sorted(expected - seen)
                raise ValueError(f"Unmatched tool_call_ids at msg_idx={msg.msg_idx}: {missing}")
            units.append(TransactionUnit(unit_idx=len(units), messages=tuple(grouped)))
            idx = j
        elif msg.role == "tool":
            raise ValueError(f"Orphaned tool receipt at msg_idx={msg.msg_idx}")
        else:
            units.append(TransactionUnit(unit_idx=len(units), messages=(msg,)))
            idx += 1
    return units


def _fold_unit_tool_outputs(unit: TransactionUnit, max_tokens: int) -> TransactionUnit:
    """Fold non-supervised tool-receipt bodies (head + tail) if a single transaction exceeds budget."""
    if unit.num_tokens <= max_tokens:
        return unit
    non_tool_tokens = sum(m.num_tokens for m in unit.messages if m.role != "tool")
    tool_msgs = [m for m in unit.messages if m.role == "tool"]
    if not tool_msgs or non_tool_tokens + len(tool_msgs) * 2 > max_tokens:
        raise ValueError(
            f"window_budget ({max_tokens}) cannot fit atomic assistant turn ({non_tool_tokens} tok)"
        )
    avail_for_tools = max_tokens - non_tool_tokens
    per_tool_cap = max(2, avail_for_tools // len(tool_msgs))

    folded: list[TurnMessage] = []
    for m in unit.messages:
        if m.role != "tool" or m.num_tokens <= per_tool_cap:
            folded.append(m)
        else:
            head = per_tool_cap // 2
            tail = per_tool_cap - head
            kept_pos = m.token_positions[:head] + m.token_positions[-tail:]
            folded.append(
                TurnMessage(
                    msg_idx=m.msg_idx,
                    role=m.role,
                    token_positions=kept_pos,
                    supervisable=False,
                    tool_call_ids=m.tool_call_ids,
                    receipt_for_call_id=m.receipt_for_call_id,
                )
            )
    return TransactionUnit(unit_idx=unit.unit_idx, messages=tuple(folded))


def _emit_window(
    window_idx: int,
    prefix_units: Sequence[TransactionUnit],
    active_units: Sequence[TransactionUnit],
    *,
    mask_prefix: bool,
) -> TrajectoryWindow:
    positions: list[int] = []
    masks: list[int] = []
    slices: list[tuple[int, int, int]] = []

    for is_prefix, group in ((True, prefix_units), (False, active_units)):
        for u in group:
            for m in u.messages:
                positions.extend(m.token_positions)
                sup = 0 if (is_prefix and mask_prefix) else (1 if m.supervisable else 0)
                masks.extend([sup] * m.num_tokens)
                slices.append((m.msg_idx, m.num_tokens, m.num_tokens))

    return TrajectoryWindow(
        window_idx=window_idx,
        token_positions=tuple(positions),
        loss_mask=tuple(masks),
        msg_slices=tuple(slices),
    )


def window_trajectory_atomic(
    messages: Sequence[TurnMessage],
    *,
    window_budget: int = 2048,
    overlap_tokens: int = 512,
    pin_first_unit: bool = True,
) -> list[TrajectoryWindow]:
    """Atomic transaction windowing with context-only (`loss_mask=0`) overlap."""
    if window_budget <= 0 or overlap_tokens < 0 or overlap_tokens >= window_budget:
        raise ValueError("Require 0 <= overlap_tokens < window_budget")
    if not messages:
        return []

    raw_units = group_atomic_transactions(messages)
    min_active_budget = max(64, window_budget - overlap_tokens)
    units = [_fold_unit_tool_outputs(u, min_active_budget) for u in raw_units]

    windows: list[TrajectoryWindow] = []
    cursor = 0
    total_units = len(units)

    while cursor < total_units:
        prefix: list[TransactionUnit] = []
        used_prefix = 0
        if cursor > 0 and overlap_tokens > 0:
            max_prefix = min(overlap_tokens, window_budget - units[cursor].num_tokens)
            if pin_first_unit and units[0].num_tokens <= max_prefix:
                prefix.append(units[0])
                used_prefix += units[0].num_tokens
            trailing: list[TransactionUnit] = []
            back = cursor - 1
            min_back = 1 if (prefix and prefix[0].unit_idx == 0) else 0
            while back >= min_back:
                cand = units[back]
                if used_prefix + cand.num_tokens > max_prefix:
                    break
                trailing.append(cand)
                used_prefix += cand.num_tokens
                back -= 1
            trailing.reverse()
            prefix.extend(trailing)

        rem = window_budget - used_prefix
        active: list[TransactionUnit] = []
        while cursor < total_units and units[cursor].num_tokens <= rem:
            active.append(units[cursor])
            rem -= units[cursor].num_tokens
            cursor += 1

        if not active:
            # Fallback if single active unit requires full window_budget without prefix.
            folded_curr = _fold_unit_tool_outputs(raw_units[cursor], window_budget)
            active.append(folded_curr)
            prefix = []
            cursor += 1

        windows.append(_emit_window(len(windows), prefix, active, mask_prefix=True))

    return windows


def window_trajectory_naive_tokens(
    messages: Sequence[TurnMessage],
    *,
    window_budget: int = 2048,
    overlap_tokens: int = 512,
) -> list[TrajectoryWindow]:
    """Naive fixed-token sliding chunker (ignores transaction boundaries and prefix loss masking)."""
    if window_budget <= 0 or overlap_tokens < 0 or overlap_tokens >= window_budget:
        raise ValueError("Require 0 <= overlap_tokens < window_budget")
    flat_pos: list[int] = []
    flat_sup: list[int] = []
    flat_msg: list[int] = []
    msg_full_len = {m.msg_idx: m.num_tokens for m in messages}

    for m in messages:
        flat_pos.extend(m.token_positions)
        flat_sup.extend([1 if m.supervisable else 0] * m.num_tokens)
        flat_msg.extend([m.msg_idx] * m.num_tokens)

    total = len(flat_pos)
    if total == 0:
        return []

    stride = window_budget - overlap_tokens
    windows: list[TrajectoryWindow] = []
    start = 0
    while start < total:
        end = min(total, start + window_budget)
        w_pos = tuple(flat_pos[start:end])
        w_mask = tuple(flat_sup[start:end])
        counts: dict[int, int] = {}
        for mid in flat_msg[start:end]:
            counts[mid] = counts.get(mid, 0) + 1
        slices = tuple((mid, cnt, msg_full_len[mid]) for mid, cnt in sorted(counts.items()))
        windows.append(
            TrajectoryWindow(
                window_idx=len(windows),
                token_positions=w_pos,
                loss_mask=w_mask,
                msg_slices=slices,
            )
        )
        if end >= total:
            break
        start += stride
    return windows


def window_trajectory_message_unmasked(
    messages: Sequence[TurnMessage],
    *,
    window_budget: int = 2048,
    overlap_tokens: int = 512,
) -> list[TrajectoryWindow]:
    """Message-boundary sliding window that splits call/receipt pairs and leaves overlap unmasked."""
    if window_budget <= 0 or overlap_tokens < 0 or overlap_tokens >= window_budget:
        raise ValueError("Require 0 <= overlap_tokens < window_budget")
    if not messages:
        return []

    windows: list[TrajectoryWindow] = []
    cursor = 0
    n = len(messages)
    while cursor < n:
        prefix_msgs: list[TurnMessage] = []
        used = 0
        if cursor > 0 and overlap_tokens > 0:
            back = cursor - 1
            while back >= 0 and used + messages[back].num_tokens <= overlap_tokens:
                prefix_msgs.append(messages[back])
                used += messages[back].num_tokens
                back -= 1
            prefix_msgs.reverse()

        rem = window_budget - used
        active_msgs: list[TurnMessage] = []
        while cursor < n and messages[cursor].num_tokens <= rem:
            active_msgs.append(messages[cursor])
            rem -= messages[cursor].num_tokens
            cursor += 1
        if not active_msgs:
            m = messages[cursor]
            trunc = TurnMessage(
                msg_idx=m.msg_idx,
                role=m.role,
                token_positions=m.token_positions[:window_budget],
                supervisable=m.supervisable,
                tool_call_ids=m.tool_call_ids,
                receipt_for_call_id=m.receipt_for_call_id,
            )
            active_msgs.append(trunc)
            prefix_msgs = []
            cursor += 1

        p_units = [TransactionUnit(i, (pm,)) for i, pm in enumerate(prefix_msgs)]
        a_units = [TransactionUnit(i, (am,)) for i, am in enumerate(active_msgs)]
        windows.append(_emit_window(len(windows), p_units, a_units, mask_prefix=False))
    return windows


def audit_trajectory_windows(
    messages: Sequence[TurnMessage],
    windows: Sequence[TrajectoryWindow],
) -> tuple[int, int, int, int, int, int, int]:
    """Return (supervisable, once, dropped, duplicated, sup_mass, broken_pairs, mask_violations)."""
    supervisable_pos: set[int] = set()
    nonsupervisable_pos: set[int] = set()
    call_to_assistant_msg: dict[str, TurnMessage] = {}
    call_to_receipt_msg: dict[str, TurnMessage] = {}
    msg_by_idx = {m.msg_idx: m for m in messages}

    for m in messages:
        if m.supervisable:
            supervisable_pos.update(m.token_positions)
        else:
            nonsupervisable_pos.update(m.token_positions)
        for cid in m.tool_call_ids:
            call_to_assistant_msg[cid] = m
        if m.receipt_for_call_id is not None:
            call_to_receipt_msg[m.receipt_for_call_id] = m

    sup_counts = {pos: 0 for pos in supervisable_pos}
    mask_violations = 0
    sup_mass = 0
    broken_pairs = 0

    for w in windows:
        for pos, mask_val in zip(w.token_positions, w.loss_mask):
            if mask_val > 0:
                sup_mass += 1
                if pos in sup_counts:
                    sup_counts[pos] += 1
                elif pos in nonsupervisable_pos:
                    mask_violations += 1

        present_map = {mid: present_toks for mid, present_toks, _full in w.msg_slices}
        involved_calls: set[str] = set()
        for mid in present_map:
            m = msg_by_idx[mid]
            involved_calls.update(m.tool_call_ids)
            if m.receipt_for_call_id is not None:
                involved_calls.add(m.receipt_for_call_id)

        for cid in involved_calls:
            a_msg = call_to_assistant_msg.get(cid)
            r_msg = call_to_receipt_msg.get(cid)
            a_intact = a_msg is not None and present_map.get(a_msg.msg_idx, 0) == a_msg.num_tokens
            r_present = r_msg is not None and present_map.get(r_msg.msg_idx, 0) >= 2
            if not (a_intact and r_present):
                broken_pairs += 1

    once = sum(1 for c in sup_counts.values() if c == 1)
    dropped = sum(1 for c in sup_counts.values() if c == 0)
    duplicated = sum(1 for c in sup_counts.values() if c >= 2)
    return (
        len(supervisable_pos),
        once,
        dropped,
        duplicated,
        sup_mass,
        broken_pairs,
        mask_violations,
    )


def audit_corpus_windows(
    strategy_name: str,
    trajectories: Sequence[Sequence[TurnMessage]],
    windows_per_traj: Sequence[Sequence[TrajectoryWindow]],
) -> WindowAuditReport:
    """Aggregate window conservation and transaction-integrity metrics over a corpus."""
    tot_sup = tot_once = tot_drop = tot_dup = tot_mass = tot_broken = tot_viol = tot_win = 0
    for msgs, wins in zip(trajectories, windows_per_traj):
        tot_win += len(wins)
        sup, once, drop, dup, mass, broken, viol = audit_trajectory_windows(msgs, wins)
        tot_sup += sup
        tot_once += once
        tot_drop += drop
        tot_dup += dup
        tot_mass += mass
        tot_broken += broken
        tot_viol += viol

    denom = float(max(tot_sup, 1))
    return WindowAuditReport(
        strategy=strategy_name,
        num_trajectories=len(trajectories),
        num_windows=tot_win,
        total_supervisable_tokens=tot_sup,
        supervised_once_tokens=tot_once,
        dropped_tokens=tot_drop,
        duplicated_tokens=tot_dup,
        exact_once_rate=tot_once / denom,
        supervision_mass_ratio=tot_mass / denom,
        broken_tool_pairs=tot_broken,
        native_mask_violations=tot_viol,
    )


def generate_synthetic_long_trajectories(
    num_trajectories: int = 40,
    *,
    seed: int = 0,
) -> list[list[TurnMessage]]:
    """Generate deterministic long multi-turn tool trajectories (with parallel calls & huge outputs)."""
    rng = random.Random(seed)
    corpus: list[list[TurnMessage]] = []

    for traj_id in range(num_trajectories):
        msgs: list[TurnMessage] = []
        pos = 0

        def _alloc(n_tok: int) -> tuple[int, ...]:
            nonlocal pos
            out = tuple(range(pos, pos + n_tok))
            pos += n_tok
            return out

        msgs.append(TurnMessage(0, "system", _alloc(rng.randint(60, 100)), supervisable=False))
        msgs.append(TurnMessage(1, "user", _alloc(rng.randint(90, 180)), supervisable=False))

        num_steps = rng.randint(12, 22)
        for step in range(num_steps):
            n_calls = 2 if rng.random() < 0.25 else 1
            cids = tuple(f"t{traj_id}_s{step}_c{k}" for k in range(n_calls))
            is_masked_error = rng.random() < 0.20
            msgs.append(
                TurnMessage(
                    msg_idx=len(msgs),
                    role="assistant",
                    token_positions=_alloc(rng.randint(110, 260)),
                    supervisable=not is_masked_error,
                    tool_call_ids=cids,
                )
            )
            for cid in cids:
                # Inject occasional oversized verbose log receipts (>1500 tokens).
                out_len = rng.randint(1600, 2200) if rng.random() < 0.12 else rng.randint(120, 420)
                msgs.append(
                    TurnMessage(
                        msg_idx=len(msgs),
                        role="tool",
                        token_positions=_alloc(out_len),
                        supervisable=False,
                        receipt_for_call_id=cid,
                    )
                )

        # Final assistant summary turn without tool calls.
        msgs.append(
            TurnMessage(
                msg_idx=len(msgs),
                role="assistant",
                token_positions=_alloc(rng.randint(120, 240)),
                supervisable=True,
            )
        )
        corpus.append(msgs)
    return corpus


def format_comparison_table(reports: Sequence[WindowAuditReport]) -> str:
    """Format multi-strategy windowing audit results as a clean Markdown table."""
    header = (
        "| Windowing Strategy | Windows | Exact-1x Supervised | Dropped "
        "| Duplicated (>=2x) | Broken Tool Pairs | Mask Violations |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for r in reports:
        pct = r.exact_once_rate * 100
        once_col = f"**{pct:.2f}%** ({r.supervised_once_tokens}/{r.total_supervisable_tokens})"
        lines.append(
            f"| `{r.strategy}` | {r.num_windows} | {once_col} "
            f"| {r.dropped_tokens} | {r.duplicated_tokens} "
            f"| **{r.broken_tool_pairs}** | {r.native_mask_violations} |"
        )
    return "\n".join(lines)


def run_demo(
    *,
    num_trajectories: int = 40,
    window_budget: int = 2048,
    overlap_tokens: int = 512,
    seed: int = 0,
) -> list[WindowAuditReport]:
    """Run all three windowing strategies on synthetic long trajectories."""
    corpus = generate_synthetic_long_trajectories(num_trajectories=num_trajectories, seed=seed)
    naive_wins = [
        window_trajectory_naive_tokens(m, window_budget=window_budget, overlap_tokens=overlap_tokens)
        for m in corpus
    ]
    msg_wins = [
        window_trajectory_message_unmasked(
            m, window_budget=window_budget, overlap_tokens=overlap_tokens
        )
        for m in corpus
    ]
    atomic_wins = [
        window_trajectory_atomic(m, window_budget=window_budget, overlap_tokens=overlap_tokens)
        for m in corpus
    ]
    return [
        audit_corpus_windows("naive_token_chunking", corpus, naive_wins),
        audit_corpus_windows("unmasked_msg_overlap", corpus, msg_wins),
        audit_corpus_windows("atomic_overlap_mask0", corpus, atomic_wins),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Atomic transaction windowing + prefix loss_mask=0 conservation demo."
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--trajectories", type=int, default=40, help="Number of trajectories")
    parser.add_argument("--window-budget", type=int, default=2048, help="Max tokens per window")
    parser.add_argument("--overlap-tokens", type=int, default=512, help="Prefix overlap tokens")
    args = parser.parse_args()

    reports = run_demo(
        num_trajectories=args.trajectories,
        window_budget=args.window_budget,
        overlap_tokens=args.overlap_tokens,
        seed=args.seed,
    )
    print(
        f"=== Long-Trajectory Windowing Audit (N={args.trajectories}, "
        f"budget={args.window_budget}, overlap={args.overlap_tokens}, seed={args.seed}) ==="
    )
    print(format_comparison_table(reports))


if __name__ == "__main__":
    main()
