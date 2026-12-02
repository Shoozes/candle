"""Compare complete teacher-forced records against the frozen qualification case."""
import argparse
import json
import math
from pathlib import Path


def read_result(path):
    record = None
    # Native diagnostics can truncate multibyte text. Decode only JSON lines.
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.startswith(b"{"):
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except UnicodeDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid UTF-8 in JSON probe line") from error
            except json.JSONDecodeError:
                continue
            fields = {"input_token_ids", "probe_token_ids", "probe_top1", "probe_logits"}
            if isinstance(value, dict) and fields <= value.keys():
                if record is not None:
                    raise ValueError("expected exactly one terminal probe record")
                record = value
    if record is None:
        raise ValueError("expected exactly one terminal probe record")
    return record


def token_ids(value, label):
    if not isinstance(value, list) or not value or any(
        type(item) is not int or not 0 <= item <= 0xFFFFFFFF for item in value
    ):
        raise ValueError(f"{label} requires nonempty U32 token IDs")
    return value


def select_case(inputs, name, native_revision):
    if (inputs.get("schema") != "candle.lfm2-moe.qualification-inputs.v1"
            or inputs.get("model_revision") != native_revision):
        raise ValueError("qualification inputs have the wrong schema or model revision")
    matches = [case for case in inputs["cases"] if case.get("name") == name]
    if len(matches) != 1:
        raise ValueError("expected exactly one frozen qualification case")
    return matches[0]


def _compare_records(reference, candidate, case, probe_ids, *, reference_revision=None, diagnostics=False):
    prompt = token_ids(case["prompt_ids"], "frozen prompt")
    forced = token_ids(case["forced_ids"], "frozen continuation")
    ids = token_ids(probe_ids, "frozen logit probes")
    positions = case["probe_positions"]
    if (len(forced) > 32 or len(ids) > 64 or not isinstance(positions, list)
            or any(type(position) is not int for position in positions)
            or positions != list(range(len(forced)))):
        raise ValueError("frozen probe positions or bounds are invalid")
    for label, record in (("reference", reference), ("candidate", candidate)):
        if record.get("teacher_forced") is not True:
            raise ValueError(f"{label} did not report a teacher-forced continuation")
        if token_ids(record.get("tokens"), f"{label} continuation") != forced:
            raise ValueError(f"{label} continuation differs from the frozen qualification case")
        if (token_ids(record.get("input_token_ids"), "prompt") != prompt
                or token_ids(record.get("probe_token_ids"), "logit probes") != ids):
            raise ValueError("probe inputs differ from the frozen qualification case")
        if len(token_ids(record.get("probe_top1"), "next-token selections")) != len(forced):
            raise ValueError("missing or extra teacher-forced probe positions")
        rows = record.get("probe_logits")
        if not isinstance(rows, list) or len(rows) != len(forced):
            raise ValueError("missing probe logit positions")
        for row in rows:
            if not isinstance(row, list) or len(row) != len(ids):
                raise ValueError("probe logit shape mismatch")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in row):
                raise ValueError("nonfinite or nonnumeric probe logit")
    top1_error = next((
        f"teacher-forced next-token selections differ at zero-based position {position} "
        f"(reference={reference_id}, candidate={candidate_id})"
        for position, (reference_id, candidate_id) in enumerate(zip(reference["probe_top1"], candidate["probe_top1"]))
        if reference_id != candidate_id
    ), None)
    if top1_error is not None and not diagnostics:
        raise ValueError(top1_error)
    rows = [[abs(x - y) for x, y in zip(left, right)]
            for left, right in zip(reference["probe_logits"], candidate["probe_logits"])]
    differences = [value for row in rows for value in row]
    if not all(math.isfinite(value) for value in differences):
        raise ValueError("nonfinite probe logit difference")
    result = dict(status="failed" if top1_error else "passed", case=case["name"], positions=len(forced),
                  logits=len(differences), exact_top1=top1_error is None,
                  max_absolute_logit_difference=max(differences),
                  rms_logit_difference=math.hypot(*differences) / math.sqrt(len(differences)))
    if reference_revision is not None:
        result["reference_revision"] = reference_revision
    if diagnostics:
        result.update(top1_error=top1_error, row_max_absolute=[max(row) for row in rows])
    return result


def compare(reference, candidate, case, probe_ids, reference_revision, *, diagnostics=False):
    if reference.get("reference_revision") != reference_revision:
        raise ValueError("reference revision differs from the source lock")
    return _compare_records(reference, candidate, case, probe_ids, reference_revision=reference_revision,
                            diagnostics=diagnostics)


def compare_candle_cpu_cuda(cpu, cuda, case, probe_ids, *, diagnostics=False):
    """Compare a retained Candle GGUF CPU trace with its CUDA candidate."""
    if cpu.get("device") != "cpu" or cpu.get("backend") != "gguf":
        raise ValueError("QAD-Q2 baseline is not a Candle GGUF CPU result")
    if cuda.get("device") != "cuda" or cuda.get("backend") != "gguf":
        raise ValueError("QAD-Q2 candidate is not a Candle GGUF CUDA result")
    result = _compare_records(cpu, cuda, case, probe_ids, diagnostics=diagnostics)
    result["comparison"] = "retained-candle-gguf-cpu-to-candle-gguf-cuda"
    return result


def compare_candle_cuda_reset(cuda, replay, case, probe_ids):
    """Compare one CUDA trace with its in-process reset replay."""
    if cuda.get("device") != "cuda" or cuda.get("backend") != "gguf":
        raise ValueError("QAD-Q2 reset source is not a Candle GGUF CUDA result")
    if replay.get("device") != "cuda" or replay.get("backend") != "gguf":
        raise ValueError("QAD-Q2 reset replay is not a Candle GGUF CUDA result")
    result = _compare_records(cuda, replay, case, probe_ids)
    result["comparison"] = "candle-gguf-cuda-reset-replay"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--q2-packet", type=Path)
    parser.add_argument("--packet-sha256")
    q2_mode = parser.add_mutually_exclusive_group()
    q2_mode.add_argument("--check-inputs-only", action="store_true",
                         help="revalidate a reviewed Q2 packet locally without launching probes or grading Jobs")
    q2_mode.add_argument("--arithmetic-only", action="store_true",
                         help="grade the two completed Q2 arithmetic Jobs before running Unicode")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    q4_args = (args.reference, args.candidate, args.inputs, args.case)
    if args.q2_packet or args.packet_sha256 or args.check_inputs_only or args.arithmetic_only:
        if not args.q2_packet or not args.packet_sha256 or any(q4_args):
            parser.error("Q2 requires --q2-packet and --packet-sha256 without legacy comparison arguments")
        from q2_cpu import check_inputs_for_launch, qualify
        try:
            if args.check_inputs_only:
                result = check_inputs_for_launch(root, args.q2_packet, args.packet_sha256)
            else:
                result = qualify(root, args.q2_packet, args.packet_sha256, arithmetic_only=args.arithmetic_only)
            print(json.dumps(result, allow_nan=False))
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        return
    if not all(q4_args):
        parser.error("legacy comparison requires --reference, --candidate, --inputs and --case")
    lock = json.loads((root / "docs/lfm2-moe/source-lock.json").read_text(encoding="utf-8"))
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    case = select_case(inputs, args.case, lock["native_revision"])
    print(json.dumps(compare(read_result(args.reference), read_result(args.candidate), case,
                             inputs["logit_probe_ids"], lock["llamacpp_revision"]), allow_nan=False))


if __name__ == "__main__":
    main()
