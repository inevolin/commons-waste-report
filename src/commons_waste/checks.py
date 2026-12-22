"""Six behavioral context-waste anti-pattern checks for UnifiedTrace sessions."""

from __future__ import annotations

from dataclasses import dataclass

from commons_waste.adapter import UnifiedTrace

OVERSIZED_2500_TOKENS = 2_500
OVERSIZED_10000_TOKENS = 10_000
SNOWBALL_CAP_TOKENS = 100_000
BATCH_CLUSTER_MIN_SIZE = 5

DEFAULT_POLLING_TOOLS: frozenset[str] = frozenset(
    {
        "sleep",
        "wait",
        "poll",
        "status",
        "check_status",
        "get_status",
        "bash_output",
        "task_output",
        "read_terminal",
        "wait_for_process",
    }
)


@dataclass(slots=True)
class TraceMetrics:
    """Strictly numeric and categorical metrics for one session."""

    trace_id: str
    harness: str
    model: str
    outcome: str
    batch_cluster_hash: str | None
    batch_cluster_size: int
    assistant_turns: int
    synthetic_messages: int
    tool_calls: int
    tool_results: int
    est_carried_tokens_total: int
    # Check 1: Oversized tool outputs
    oversized_tool_results_2500tok: int
    oversized_tool_results_10000tok: int
    est_tool_tokens_total: int
    est_tool_tokens_oversized_2500: int
    est_carried_tokens_oversized_tools: int
    # Check 2: Context snowballing
    est_carried_tokens_over_100k_cap: int
    turns_over_100k_cap: int
    max_turn_est_tokens: int
    exceeds_100_turns: bool
    exceeds_200_turns: bool
    # Check 3: Duplicate exact tool calls
    duplicate_tool_calls: int
    duplicate_tool_calls_excl_polling: int
    est_duplicate_tool_result_tokens: int
    est_carried_tokens_duplicate_tools: int
    # Check 4: Tool error and retry loops
    error_tool_results: int
    error_retry_loops: int
    est_carried_tokens_error_tools: int
    # Check 5: Mid-session model switching
    model_switches: int
    est_tokens_at_model_switches: int
    # Check 6: Reasoning-to-output bloat
    reasoning_logged: bool
    est_reasoning_tokens: int
    est_visible_assistant_tokens: int
    # Attachments (tracked separately from text tokens)
    attachment_count: int
    attachment_bytes: int

    def to_cc0_label(self, schema_version: str, snapshot_utc: str) -> dict:
        """Export the exact CC0-1.0 per-trace numeric label schema from SPEC.md."""
        return {
            "schema_version": schema_version,
            "snapshot_utc": snapshot_utc,
            "trace_id": self.trace_id,
            "harness": self.harness,
            "model": self.model,
            "outcome": self.outcome,
            "batch_cluster_size": int(self.batch_cluster_size),
            "assistant_turns": int(self.assistant_turns),
            "tool_calls": int(self.tool_calls),
            "tool_results": int(self.tool_results),
            "est_carried_tokens_total": int(self.est_carried_tokens_total),
            "oversized_tool_results_2500tok": int(self.oversized_tool_results_2500tok),
            "oversized_tool_results_10000tok": int(self.oversized_tool_results_10000tok),
            "est_carried_tokens_oversized_tools": int(self.est_carried_tokens_oversized_tools),
            "est_carried_tokens_over_100k_cap": int(self.est_carried_tokens_over_100k_cap),
            "duplicate_tool_calls": int(self.duplicate_tool_calls),
            "est_carried_tokens_duplicate_tools": int(self.est_carried_tokens_duplicate_tools),
            "error_tool_results": int(self.error_tool_results),
            "error_retry_loops": int(self.error_retry_loops),
            "model_switches": int(self.model_switches),
            "est_tokens_at_model_switches": int(self.est_tokens_at_model_switches),
            "reasoning_logged": bool(self.reasoning_logged),
            "est_reasoning_tokens": int(self.est_reasoning_tokens),
            "est_visible_assistant_tokens": int(self.est_visible_assistant_tokens),
            "attachment_count": int(self.attachment_count),
            "attachment_bytes": int(self.attachment_bytes),
        }


def analyze_trace(
    trace: UnifiedTrace,
    polling_tools: frozenset[str] = DEFAULT_POLLING_TOOLS,
) -> TraceMetrics:
    """Run all 6 behavioral context-waste checks on a UnifiedTrace."""
    messages = trace.messages

    # Pre-compute how many non-synthetic assistant turns remain strictly after index i.
    n_msgs = len(messages)
    remaining_assistant_after = [0] * n_msgs
    running_assistant = 0
    for idx in range(n_msgs - 1, -1, -1):
        remaining_assistant_after[idx] = running_assistant
        m = messages[idx]
        if m.role == "assistant" and not m.is_synthetic:
            running_assistant += 1

    assistant_turns = 0
    synthetic_messages = 0
    tool_calls_total = 0
    tool_results_total = 0

    cumulative_context = 0
    est_carried_tokens_total = 0

    # Check 1
    oversized_2500 = 0
    oversized_10000 = 0
    est_tool_tokens_total = 0
    est_tool_tokens_oversized_2500 = 0
    est_carried_oversized = 0

    # Check 2
    est_carried_over_100k = 0
    turns_over_100k = 0
    max_turn_tokens = 0

    # Check 3
    seen_call_sigs: set[str] = set()
    dup_call_ids: set[str] = set()
    call_id_to_tool_name: dict[str, str] = {}
    duplicate_calls = 0
    duplicate_calls_excl_polling = 0
    est_dup_tool_result_tokens = 0
    est_carried_dup_tools = 0

    # Check 4
    error_tool_results = 0
    est_carried_error_tools = 0
    consecutive_errors = 0
    error_retry_loops = 0
    # Track recent error turns per tool name: tool_name -> (error_turn_idx, same_tool_calls_since, loop_counted)
    recent_tool_error: dict[str, list] = {}

    # Check 5
    prev_model: str | None = None
    model_switches = 0
    est_tokens_at_switches = 0

    # Check 6
    est_reasoning_tokens = 0
    est_visible_assistant_tokens = 0

    # Attachments
    attachment_count = 0
    attachment_bytes = 0

    for idx, msg in enumerate(messages):
        attachment_count += msg.attachment_count
        attachment_bytes += msg.attachment_bytes

        if msg.is_synthetic:
            synthetic_messages += 1

        if msg.role == "assistant" and not msg.is_synthetic:
            assistant_turns += 1
            turn_carried = cumulative_context
            est_carried_tokens_total += turn_carried
            if turn_carried > max_turn_tokens:
                max_turn_tokens = turn_carried
            if turn_carried > SNOWBALL_CAP_TOKENS:
                est_carried_over_100k += turn_carried
                turns_over_100k += 1

            # Check 5: Mid-session model switch (non-synthetic models only)
            if msg.model and msg.model not in ("unknown", "<synthetic>"):
                if prev_model is not None and msg.model != prev_model:
                    model_switches += 1
                    est_tokens_at_switches += turn_carried
                prev_model = msg.model

            # Check 6: Reasoning vs visible assistant output
            est_reasoning_tokens += msg.reasoning_est_tokens
            est_visible_assistant_tokens += msg.content_est_tokens

            # Check 3 & 4: Tool calls emitted by assistant
            tool_call_tokens = 0
            for tc in msg.tool_calls:
                tool_calls_total += 1
                tool_call_tokens += tc.est_tokens
                if tc.call_id:
                    call_id_to_tool_name[tc.call_id] = tc.tool_name

                if tc.signature_hash in seen_call_sigs:
                    duplicate_calls += 1
                    if tc.tool_name not in polling_tools:
                        duplicate_calls_excl_polling += 1
                    if tc.call_id:
                        dup_call_ids.add(tc.call_id)
                else:
                    seen_call_sigs.add(tc.signature_hash)

                # Retry loop detection: >= 3 calls to same tool within 4 turns after an error
                err_state = recent_tool_error.get(tc.tool_name)
                if err_state is not None:
                    err_turn, call_count, counted = err_state
                    if assistant_turns - err_turn <= 4:
                        call_count += 1
                        err_state[1] = call_count
                        if call_count >= 3 and not counted:
                            error_retry_loops += 1
                            err_state[2] = True
                    else:
                        del recent_tool_error[tc.tool_name]

            cumulative_context += msg.content_est_tokens + tool_call_tokens

        elif msg.role == "tool":
            tool_results_total += 1
            tok = msg.content_est_tokens
            rem_turns = remaining_assistant_after[idx]
            carried = tok * rem_turns
            est_tool_tokens_total += tok

            # Check 1: Oversized tool outputs
            if tok >= OVERSIZED_2500_TOKENS:
                oversized_2500 += 1
                est_tool_tokens_oversized_2500 += tok
                est_carried_oversized += carried
            if tok >= OVERSIZED_10000_TOKENS:
                oversized_10000 += 1

            # Check 3: Duplicate tool result carry
            if msg.tool_call_id and msg.tool_call_id in dup_call_ids:
                est_dup_tool_result_tokens += tok
                est_carried_dup_tools += carried

            # Check 4: Tool error & retry loops
            if msg.is_tool_error:
                error_tool_results += 1
                est_carried_error_tools += carried
                consecutive_errors += 1
                if consecutive_errors == 2:
                    error_retry_loops += 1
                t_name = call_id_to_tool_name.get(msg.tool_call_id or "", "unknown")
                if t_name != "unknown":
                    recent_tool_error[t_name] = [assistant_turns, 0, consecutive_errors >= 2]
            else:
                consecutive_errors = 0

            cumulative_context += tok

        else:
            # user, system, or synthetic placeholder
            cumulative_context += msg.content_est_tokens

    return TraceMetrics(
        trace_id=trace.trace_id,
        harness=trace.harness,
        model=trace.model,
        outcome=trace.outcome,
        batch_cluster_hash=trace.batch_cluster_hash,
        batch_cluster_size=trace.batch_cluster_size,
        assistant_turns=assistant_turns,
        synthetic_messages=synthetic_messages,
        tool_calls=tool_calls_total,
        tool_results=tool_results_total,
        est_carried_tokens_total=est_carried_tokens_total,
        oversized_tool_results_2500tok=oversized_2500,
        oversized_tool_results_10000tok=oversized_10000,
        est_tool_tokens_total=est_tool_tokens_total,
        est_tool_tokens_oversized_2500=est_tool_tokens_oversized_2500,
        est_carried_tokens_oversized_tools=est_carried_oversized,
        est_carried_tokens_over_100k_cap=est_carried_over_100k,
        turns_over_100k_cap=turns_over_100k,
        max_turn_est_tokens=max_turn_tokens,
        exceeds_100_turns=assistant_turns > 100,
        exceeds_200_turns=assistant_turns > 200,
        duplicate_tool_calls=duplicate_calls,
        duplicate_tool_calls_excl_polling=duplicate_calls_excl_polling,
        est_duplicate_tool_result_tokens=est_dup_tool_result_tokens,
        est_carried_tokens_duplicate_tools=est_carried_dup_tools,
        error_tool_results=error_tool_results,
        error_retry_loops=error_retry_loops,
        est_carried_tokens_error_tools=est_carried_error_tools,
        model_switches=model_switches,
        est_tokens_at_model_switches=est_tokens_at_switches,
        reasoning_logged=est_reasoning_tokens > 0,
        est_reasoning_tokens=est_reasoning_tokens,
        est_visible_assistant_tokens=est_visible_assistant_tokens,
        attachment_count=attachment_count,
        attachment_bytes=attachment_bytes,
    )
