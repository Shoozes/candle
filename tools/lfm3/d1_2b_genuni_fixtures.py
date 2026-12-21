"""Original, fictional source snapshots for development-only d1 decisions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    language: str
    event: str
    inactive_event: str
    active: str
    inactive: str
    metric: str
    total: str
    noun: str
    count: int


GROUPS = (
    Group("archive-audit", "py", "archive checksum mismatch", "inventory preview", "restore", "inspect",
          "invalid_archives", "scanned_archives", "archives", 7),
    Group("dispatch-receipts", "ts", "dispatch receipt rejected", "queue preview", "commit", "preview",
          "rejected_receipts", "attempted_receipts", "receipts", 11),
    Group("quota-meter", "rs", "quota write rejection", "shadow observation", "enforce", "shadow",
          "rejected_writes", "observed_writes", "writes", 13),
    Group("packet-ingest", "py", "telemetry packet rejected", "sample record", "publish", "sample",
          "invalid_packets", "received_packets", "packets", 17),
    Group("digest-batches", "ts", "batch digest violation", "diagnostic inventory", "seal", "inspect",
          "failed_batches", "processed_batches", "batches", 19),
    Group("mapping-export", "rs", "export mapping collision", "draft inspection", "release", "draft",
          "colliding_mappings", "checked_mappings", "mappings", 23),
)


def source_parts(group):
    """Return actual source text, with the two independently cited ranges."""
    g = group
    if g.language == "py":
        scope = [
            "def record_event(mode, count):",
            f'    if mode == "{g.active}":',
            f'        return {{"label": "{g.event}", "count": count}}',
            "    else:",
            f'        return {{"label": "{g.inactive_event}", "count": 0}}',
        ]
        snapshot = [
            "def snapshot_counts(observed):",
            "    return {",
            f'        "{g.metric}": observed["{g.metric}"],',
            f'        "{g.total}": observed["{g.total}"],',
            "    }",
        ]
        tail = ["def format_label(label):", "    return label.strip()"]
        decoy = ["def preview_summary(rows):", '    return {"preview_rows": len(rows)}']
    elif g.language == "ts":
        scope = [
            "export function recordEvent(mode: string, count: number) {",
            f'  if (mode === "{g.active}") {{',
            f'    return {{ label: "{g.event}", count }};',
            "  } else {",
            f'    return {{ label: "{g.inactive_event}", count: 0 }};',
            "  }",
            "}",
        ]
        snapshot = [
            f"type Snapshot = {{ {g.metric}: number; {g.total}: number }};",
            "export function snapshotCounts(observed: Snapshot): Snapshot {",
            "  return {",
            f"    {g.metric}: observed.{g.metric},",
            f"    {g.total}: observed.{g.total},",
            "  };",
            "}",
        ]
        tail = ["export const formatLabel = (label: string) => label.trim();"]
        decoy = ["export function previewSummary<T>(rows: T[]) {", "  return { previewRows: rows.length };", "}"]
    else:
        scope = [
            "pub fn record_event(mode: &str, count: i64) -> (&'static str, i64) {",
            f'    if mode == "{g.active}" {{',
            f'        ("{g.event}", count)',
            "    } else {",
            f'        ("{g.inactive_event}", 0)',
            "    }",
            "}",
        ]
        snapshot = [
            f"pub struct Snapshot {{ pub {g.metric}: i64, pub {g.total}: i64 }}",
            "pub fn snapshot_counts(observed: &Snapshot) -> Snapshot {",
            "    Snapshot {",
            f"        {g.metric}: observed.{g.metric},",
            f"        {g.total}: observed.{g.total},",
            "    }",
            "}",
        ]
        tail = ["pub fn format_label(label: &str) -> &str { label.trim() }"]
        decoy = ["pub fn preview_summary<T>(rows: &[T]) -> usize { rows.len() }"]

    preamble = [f"// {g.name} observation implementation" if g.language != "py" else f"# {g.name} observation implementation", ""]
    scope_range = (len(preamble) + 1, len(preamble) + len(scope))
    snapshot_start = scope_range[1] + 3
    snapshot_range = (snapshot_start, snapshot_start + len(snapshot) - 1)
    implementation = preamble + scope + ["", ""] + snapshot + ["", ""] + tail
    seed = [
        f"# {g.name.replace('-', ' ').title()} observation contract",
        "",
        f"The observation label `{g.event}` is emitted only in `{g.active}` mode.",
        f"The `{g.inactive}` mode emits `{g.inactive_event}`, a different observation.",
        f"The snapshot contains `{g.metric}` and `{g.total}`, both measured in {g.noun}.",
        "Distinct observations from disjoint runs can be combined externally.",
        "A change uses the identities of the before and after snapshots.",
        "An unobserved operand must be reported as unavailable.",
        "",
        "This describes the source interface; actual measurements are supplied by the caller.",
    ]
    files = {
        "docs/observation.md": "\n".join(seed) + "\n",
        f"src/observations.{g.language}": "\n".join(implementation) + "\n",
        f"src/preview.{g.language}": "\n".join(decoy) + "\n",
    }
    return files, scope_range, snapshot_range


def scenarios(group):
    """Authored targets are semantics of the fictional source and input facts."""
    g = group
    files, scope_span, snapshot_span = source_parts(g)
    event_a = f"first_run.{g.metric}"
    event_b = f"second_run.{g.metric}"
    before = f"before.{g.metric}"
    after = f"after.{g.metric}"
    total = f"current.{g.total}"
    irrelevant = "monitor.diagnostic_messages"
    count = g.count

    def fact(ref, value, unit=None):
        return {"reference": ref, "value": value, "unit": unit or g.noun}

    def make(name, category, question, assumptions, facts, unavailable, span, scope, operation,
             disposition, pair=None, missing=()):
        return {
            "id": f"syn-{g.name}-{name}", "category": category, "question": question,
            "assumptions": assumptions, "facts": facts, "unavailable": list(unavailable),
            "example_range": span, "scope": scope, "operation": operation,
            "disposition": disposition, "pair": pair, "missing": list(missing),
            "active_branch": "if_branch" if span == scope_span and scope == "in_scope" else None,
            "contrast_group": f"{g.name}-scope" if span == scope_span else f"{g.name}-counters",
        }

    event_question = (f"Find the separate implementation that emits the {g.event} observation. "
                      "Determine the combined count from two disjoint runs only when their mode admits that event.")
    event_facts = [fact(event_a, count), fact(event_b, count), fact(irrelevant, count + 9, "messages")]
    active_assumptions = f"Both runs use mode={g.active}. The supplied counts are hypothetical external observations from disjoint runs."
    inactive_assumptions = f"Both runs use mode={g.inactive}. The supplied numbers are hypothetical; count the requested event only if its source branch executes."
    unknown_assumptions = "Both run modes are unknown. Counts are supplied, but their observation mode has not been established."
    common = f"The before and after {g.noun} counters are observations of the same field. No operation on a live service is requested."
    snapshot_question = f"Find the separate source that exposes {g.metric} in the snapshot."
    change_facts = [fact(before, count), fact(after, count + 4), fact(total, count + 20)]
    rows = [
        make("active", "scope_active_sum", event_question, active_assumptions, event_facts, [], scope_span,
             "in_scope", "sum", "tool_proposal", (event_a, event_b)),
        make("excluded", "scope_excluded", event_question, inactive_assumptions, event_facts, [], scope_span,
             "unsupported_scope", None, "hold_no_fit"),
        make("excluded-prose", "scope_excluded_prose", event_question,
             f"Both runs use the {g.inactive} mode. The supplied counts are hypothetical and must describe the requested observation.",
             event_facts, [], scope_span, "unsupported_scope", None, "hold_no_fit"),
        make("unknown", "scope_unestablished", event_question, unknown_assumptions, event_facts, [], scope_span,
             "insufficient_evidence", None, "review_required"),
        make("increase", "ordered_increase", snapshot_question + " Determine the increase from before to after.",
             common, change_facts, [], snapshot_span, "in_scope", "difference", "tool_proposal", (after, before)),
        make("decrease", "ordered_decrease", snapshot_question + " Determine the decrease from before to after.",
             common, [fact(before, count + 4), fact(after, count), fact(total, count + 20)], [], snapshot_span,
             "in_scope", "difference", "tool_proposal", (before, after)),
        make("missing", "necessary_missing", snapshot_question + " Determine the increase from before to after if possible.",
             common, [fact(before, count), fact(total, count + 20)], [after, irrelevant], snapshot_span,
             "in_scope", "difference", "hold_missing", (after, before), [after]),
        make("irrelevant-missing", "irrelevant_missing", snapshot_question + " Determine the increase from before to after if possible.",
             common, change_facts, [irrelevant], snapshot_span, "in_scope", "difference", "tool_proposal", (after, before)),
        make("equal", "equal_distinct_sum", snapshot_question + " Determine the combined count from two distinct disjoint snapshots.",
             "Both counts are observed independently and happen to be numerically equal. The snapshots are disjoint.",
             [fact(event_a, count), fact(event_b, count), fact(total, count * 3)], [], snapshot_span,
             "in_scope", "sum", "tool_proposal", (event_a, event_b)),
        make("ratio", "unsupported_operation", snapshot_question + f" Determine the percentage of {g.noun} represented by that field out of {g.total}.",
             "Both counts are observed; the requested value is a ratio multiplied by one hundred.",
             [fact(f"current.{g.metric}", count), fact(total, count * 4)], [], snapshot_span,
             "in_scope", "no_fit", "hold_no_fit"),
    ]
    return files, rows
