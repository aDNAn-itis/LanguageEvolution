"""LLM-based morphological segmentation workflow."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .log_io import usage_with_cost
from .model_client import LLMClient, generate_llm_response


DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent / "segmentation_prompt.txt"


def load_prompt_template(prompt_file: Optional[Path] = None) -> str:
    path = prompt_file.expanduser().resolve() if prompt_file is not None else DEFAULT_PROMPT_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Prompt template not found: {path}. "
            "Provide --prompt-file or check that segmentation_prompt.txt "
            "is bundled with the package."
        )
    template = path.read_text(encoding="utf-8")
    required_placeholders = ("{{language}}", "{{lemma}}", "{{form_type}}", "{{forms_block}}")
    missing = [token for token in required_placeholders if token not in template]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Prompt template {path} is missing placeholders: {missing_text}")
    return template


def _forms_block(forms_by_cell: Dict[str, str], cell_order: Sequence[str]) -> str:
    lines: List[str] = []
    for cell in cell_order:
        if cell in forms_by_cell:
            lines.append(f"{cell}: {forms_by_cell[cell]}")
    return "\n".join(lines)


def create_segmentation_prompt(
    lemma: str,
    forms_by_cell: Dict[str, str],
    *,
    language: str,
    cell_order: Sequence[str],
    prompt_template: str,
    use_ipa: bool = True,
    feedback: Optional[str] = None,
) -> str:
    """Create a prompt from a template file, optionally appending retry feedback."""
    form_type = "IPA phonological transcriptions" if use_ipa else "orthographic forms"
    forms_block = _forms_block(forms_by_cell, cell_order)
    rendered = (
        prompt_template.replace("{{language}}", language)
        .replace("{{lemma}}", lemma)
        .replace("{{form_type}}", form_type)
        .replace("{{forms_block}}", forms_block)
    )
    if feedback:
        return f"{rendered.rstrip()}\n\n{feedback.strip()}\n"
    return rendered


def parse_llm_response(response_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON response body (optionally wrapped in markdown fences)."""
    text = response_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


MAX_FEEDBACK_ISSUES = 5


def _collect_validation_issues(
    segmentations: Any,
    forms_by_cell: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Return a list of structured validation issues (empty if the output is valid)."""
    if not isinstance(segmentations, dict):
        return [{"kind": "not_an_object"}]

    issues: List[Dict[str, Any]] = []
    expected_cells = set(forms_by_cell.keys())
    returned_cells = set(segmentations.keys())
    missing = sorted(expected_cells - returned_cells)
    extra = sorted(returned_cells - expected_cells)
    if missing or extra:
        issues.append({"kind": "cell_label_mismatch", "missing": missing, "extra": extra})
        # Skip per-cell checks when the label set itself is off: cell references below
        # may not exist in forms_by_cell.
        return issues

    for cell, entry in segmentations.items():
        if not isinstance(entry, dict):
            issues.append({"kind": "entry_not_object", "cell": cell})
            continue
        stem = entry.get("stem")
        suffix = entry.get("suffix", "")
        if not isinstance(stem, str) or not isinstance(suffix, str):
            issues.append({"kind": "non_string_stem_suffix", "cell": cell})
            continue
        form = forms_by_cell[cell]
        reconstructed = stem if suffix == "" else f"{stem} {suffix}"
        if reconstructed != form:
            issues.append(
                {
                    "kind": "reconstruction_mismatch",
                    "cell": cell,
                    "stem": stem,
                    "suffix": suffix,
                    "got": reconstructed,
                    "expected": form,
                }
            )
    return issues


def _format_validation_error(issues: Sequence[Dict[str, Any]]) -> str:
    """Render the first issue as a single string (matches the legacy trace-log format)."""
    if not issues:
        return ""
    issue = issues[0]
    kind = issue.get("kind")
    if kind == "not_an_object":
        return "segmentations is not a JSON object"
    if kind == "cell_label_mismatch":
        parts: List[str] = []
        if issue.get("missing"):
            parts.append(f"missing cells: {issue['missing']}")
        if issue.get("extra"):
            parts.append(f"unexpected cells: {issue['extra']}")
        return "cell-label mismatch (" + "; ".join(parts) + ")"
    if kind == "entry_not_object":
        return f"segmentation for {issue['cell']!r} is not an object"
    if kind == "non_string_stem_suffix":
        return f"segmentation for {issue['cell']!r} has non-string stem/suffix"
    if kind == "reconstruction_mismatch":
        return (
            f"stem+suffix does not reproduce form for {issue['cell']!r}: "
            f"got {issue['got']!r}, expected {issue['expected']!r}"
        )
    return str(issue)


def _validate_segmentations(
    segmentations: Any,
    forms_by_cell: Dict[str, str],
) -> Optional[str]:
    """Return an error string if the LLM output violates tokenization/cell-label rules."""
    issues = _collect_validation_issues(segmentations, forms_by_cell)
    return _format_validation_error(issues) if issues else None


def _build_validation_feedback(issues: Sequence[Dict[str, Any]]) -> str:
    """Build a corrective addendum summarising the most recent validation issues."""
    lines = [
        "## Feedback on your previous attempt",
        "",
        "Your previous JSON response did not pass strict validation. Please read the "
        "specific issues below and revise your segmentation.",
        "",
    ]

    reconstruction_seen = False
    top_level = [issue for issue in issues if issue.get("kind") == "cell_label_mismatch"]
    if top_level:
        issue = top_level[0]
        missing = issue.get("missing") or []
        extra = issue.get("extra") or []
        parts: List[str] = []
        if missing:
            parts.append(f"missing cells {missing}")
        if extra:
            parts.append(f"unexpected cells {extra}")
        lines.append(
            "- Cell-label mismatch: " + "; ".join(parts) + ". Return exactly the cell "
            "labels listed in the `Inflected forms` block, byte-for-byte."
        )

    cell_issues = [issue for issue in issues if issue.get("kind") != "cell_label_mismatch"]
    for issue in cell_issues[:MAX_FEEDBACK_ISSUES]:
        kind = issue.get("kind")
        if kind == "reconstruction_mismatch":
            reconstruction_seen = True
            lines.append(
                f"- cell `{issue['cell']}`: your `stem + ' ' + suffix` reconstructed "
                f"`{issue['got']}`, but the input form is `{issue['expected']}`."
            )
        elif kind == "entry_not_object":
            lines.append(
                f"- cell `{issue['cell']}`: the segmentation value must be a JSON "
                f"object with string `stem` and `suffix` fields."
            )
        elif kind == "non_string_stem_suffix":
            lines.append(
                f"- cell `{issue['cell']}`: both `stem` and `suffix` must be strings "
                f"(use an empty string `\"\"` for a zero suffix)."
            )
        elif kind == "not_an_object":
            lines.append("- The top-level `segmentations` value must be a JSON object.")

    remaining = len(cell_issues) - MAX_FEEDBACK_ISSUES
    if remaining > 0:
        lines.append(f"- (...plus {remaining} further cell-level issue(s) not listed here.)")

    if reconstruction_seen:
        lines += [
            "",
            "For every flagged cell, reconsider both of the following, in order:",
            "1. **Tokenisation.** Every space-separated chunk in the input form is one "
            "atomic token (for example `eː`, `tʃ`, `ˈa`, `ʃʃ` are each one token). If "
            "your reconstruction differs from the input by a single space or a single "
            "diacritic (e.g. `e ː` vs `eː`, or `'e` vs `ˈe`), you split or merged tokens "
            "incorrectly. Rebuild `stem` and `suffix` as literal sub-sequences of the "
            "input's space-separated tokens with single spaces preserved.",
            "2. **Stem alternation.** If the stem substring in this cell genuinely "
            "differs from the stems you used in other cells - in segments, in stress "
            "placement, or in the presence/absence of a stem-final glide - assign a "
            "distinct `stem_id` for this cell. Distinct surface stem substrings receive "
            "distinct stem IDs (see Example 2 in the instructions). Do not force a "
            "single stem to cover cells whose surface stems are not literally identical.",
        ]

    lines += [
        "",
        "Return a fresh, complete JSON object matching the Output format. Cells that "
        "were already correct in your previous attempt should keep the same segmentation.",
    ]
    return "\n".join(lines)


def _build_parse_feedback() -> str:
    return (
        "## Feedback on your previous attempt\n\n"
        "Your previous response could not be parsed as a JSON object. Return ONLY a "
        "JSON object matching the Output format, with no prose before or after, no "
        "markdown code fences, and no trailing commentary."
    )


def _build_api_error_feedback(error_message: str) -> str:
    return (
        "## Feedback on your previous attempt\n\n"
        "The previous request failed before a response was produced "
        f"(error: {error_message}). Please produce a fresh JSON response matching the "
        "Output format."
    )


def segment_lexeme_forms(
    client: LLMClient,
    lexeme: str,
    lemma: str,
    forms_by_cell: Dict[str, str],
    *,
    language: str,
    cell_order: Sequence[str],
    prompt_template: str,
    model_name: str = "google/gemini-3-flash-preview",
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
    input_cost_per_million_tokens: Optional[float] = None,
    output_cost_per_million_tokens: Optional[float] = None,
    max_retries: int = 2,
    retry_delay: float = 2.0,
    trace_records: Optional[List[Dict[str, Any]]] = None,
    include_raw_response: bool = False,
) -> Optional[Dict[str, Dict[str, str]]]:
    """Segment forms for one lexeme via an LLM API."""

    def _make_prompt(feedback: Optional[str]) -> str:
        return create_segmentation_prompt(
            lemma,
            forms_by_cell,
            language=language,
            cell_order=cell_order,
            prompt_template=prompt_template,
            feedback=feedback,
        )

    feedback: Optional[str] = None

    for attempt in range(max_retries):
        started_at = time.time()
        prompt = _make_prompt(feedback)
        try:
            response_text = generate_llm_response(
                client,
                model_name,
                prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            parsed = parse_llm_response(response_text)
            if parsed and "segmentations" in parsed:
                segmentations = parsed["segmentations"]
                issues = _collect_validation_issues(segmentations, forms_by_cell)
                validation_error = _format_validation_error(issues) if issues else None
                if validation_error is None:
                    usage = usage_with_cost(
                        client.last_usage,
                        input_cost_per_million_tokens=input_cost_per_million_tokens,
                        output_cost_per_million_tokens=output_cost_per_million_tokens,
                    )
                    if trace_records is not None:
                        trace_records.append(
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "lexeme": lexeme,
                                "lemma": lemma,
                                "provider": client.provider,
                                "model": model_name,
                                "attempt": attempt + 1,
                                "status": "success",
                                "duration_seconds": round(time.time() - started_at, 3),
                                "usage": usage,
                                "response_text": response_text if include_raw_response else None,
                                "segmentations_count": len(segmentations),
                            }
                        )
                    return segmentations

                print(
                    f"Warning: invalid segmentation output for {lemma} "
                    f"(attempt {attempt + 1}): {validation_error}"
                )
                usage = usage_with_cost(
                    client.last_usage,
                    input_cost_per_million_tokens=input_cost_per_million_tokens,
                    output_cost_per_million_tokens=output_cost_per_million_tokens,
                )
                if trace_records is not None:
                    trace_records.append(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "lexeme": lexeme,
                            "lemma": lemma,
                            "provider": client.provider,
                            "model": model_name,
                            "attempt": attempt + 1,
                            "status": "validation_failure",
                            "duration_seconds": round(time.time() - started_at, 3),
                            "usage": usage,
                            "response_text": response_text if include_raw_response else None,
                            "error": validation_error,
                        }
                    )
                feedback = _build_validation_feedback(issues)
            else:
                print(f"Warning: failed to parse response for {lemma} (attempt {attempt + 1})")
                usage = usage_with_cost(
                    client.last_usage,
                    input_cost_per_million_tokens=input_cost_per_million_tokens,
                    output_cost_per_million_tokens=output_cost_per_million_tokens,
                )
                if trace_records is not None:
                    trace_records.append(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "lexeme": lexeme,
                            "lemma": lemma,
                            "provider": client.provider,
                            "model": model_name,
                            "attempt": attempt + 1,
                            "status": "parse_failure",
                            "duration_seconds": round(time.time() - started_at, 3),
                            "usage": usage,
                            "response_text": response_text if include_raw_response else None,
                            "error": "Failed to parse JSON response",
                        }
                    )
                feedback = _build_parse_feedback()
        except Exception as exc:  # pragma: no cover - network failure path
            print(f"Error segmenting {lemma} (attempt {attempt + 1}): {exc}")
            usage = usage_with_cost(
                client.last_usage,
                input_cost_per_million_tokens=input_cost_per_million_tokens,
                output_cost_per_million_tokens=output_cost_per_million_tokens,
            )
            if trace_records is not None:
                trace_records.append(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "lexeme": lexeme,
                        "lemma": lemma,
                        "provider": client.provider,
                        "model": model_name,
                        "attempt": attempt + 1,
                        "status": "error",
                        "duration_seconds": round(time.time() - started_at, 3),
                        "usage": usage,
                        "response_text": (
                            client.last_response_text if include_raw_response else None
                        ),
                        "error": str(exc),
                    }
                )
            feedback = _build_api_error_feedback(str(exc))
        if attempt < max_retries - 1:
            time.sleep(retry_delay)

    return None
