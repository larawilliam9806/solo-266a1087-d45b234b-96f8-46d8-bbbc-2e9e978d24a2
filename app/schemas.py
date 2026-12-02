"""Request/response schemas for the decoding endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .models import BOS_ID, EOS_ID, VOCAB_SIZE


def _check_token_ids(ids: list[int]) -> list[int]:
    for tok in ids:
        if not 0 <= tok < VOCAB_SIZE:
            raise ValueError(f"token id {tok} out of range [0, {VOCAB_SIZE})")
    return ids


class SpeculativeDecodeRequest(BaseModel):
    """Inputs provided by the inference engineer."""

    prompt_token_ids: list[int] = Field(
        ..., max_length=1024, description="prompt as token ids"
    )
    max_new_tokens: int = Field(
        ..., ge=0, le=512, description="generation length cap"
    )
    max_positions_per_round: int = Field(
        ..., ge=1, le=64,
        description="max candidate positions verified per round (gamma)",
    )

    _valid_ids = field_validator("prompt_token_ids")(_check_token_ids)


class GreedyDecodeRequest(BaseModel):
    prompt_token_ids: list[int] = Field(..., max_length=1024)
    max_new_tokens: int = Field(..., ge=0, le=512)

    _valid_ids = field_validator("prompt_token_ids")(_check_token_ids)


class RoundTraceOut(BaseModel):
    round_index: int
    drafted_token_ids: list[int]
    num_accepted: int
    appended_token_ids: list[int]
    verified_positions: int


class SpeculativeDecodeResponse(BaseModel):
    token_ids: list[int]
    num_tokens: int
    stop_reason: Literal["eos", "max_new_tokens"]
    num_target_model_calls: int
    total_verified_positions: int
    num_draft_model_calls: int
    rounds: list[RoundTraceOut]


class GreedyDecodeResponse(BaseModel):
    token_ids: list[int]
    num_tokens: int
    stop_reason: Literal["eos", "max_new_tokens"]
    num_target_model_calls: int


class ModelCard(BaseModel):
    name: str
    kind: str
    table_shape: list[int]
    num_parameters: int
    weights_file: str
    sha256: str


class ModelsInfoResponse(BaseModel):
    vocab_size: int
    eos_token_id: int
    bos_token_id: int
    weights_seed: int
    draft: ModelCard
    target: ModelCard


# ---------------------------------------------------------------------------
# Weight-change impact analysis (record reuse triage)
# ---------------------------------------------------------------------------


def _parse_context_key(key: str) -> list[int]:
    """Parse compact context keys: ``"45"`` (draft) or ``"55,22"`` (target)."""
    text = str(key).strip()
    for ch in "[](){}":
        text = text.replace(ch, " ")
    for sep in (",", ":", ";", "/", "|"):
        text = text.replace(sep, " ")
    parts = [p for p in text.split() if p]
    return [int(p) for p in parts]


class AnalysisRecordIn(BaseModel):
    """One retained trial record: original request + full response.

    The request fields may be flattened onto the record or nested under
    ``request``; the response may be nested under ``response`` or flattened
    (``token_ids`` / ``rounds`` on the record itself).
    """

    record_id: str | None = Field(default=None, max_length=128)
    prompt_token_ids: list[int] = Field(default_factory=list, max_length=1024)
    max_new_tokens: int = Field(default=32, ge=0, le=512)
    max_positions_per_round: int = Field(default=4, ge=1, le=64)
    response: SpeculativeDecodeResponse
    request: SpeculativeDecodeRequest | None = None

    _valid_prompt = field_validator("prompt_token_ids")(_check_token_ids)

    @model_validator(mode="before")
    @classmethod
    def _accept_nested_or_flat(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        req = data.get("request")
        if isinstance(req, dict):
            for key in (
                "prompt_token_ids",
                "max_new_tokens",
                "max_positions_per_round",
            ):
                if key in req and key not in merged:
                    merged[key] = req[key]
        if not isinstance(data.get("response"), dict) and (
            "rounds" in data or "token_ids" in data
        ):
            merged["response"] = {
                key: data[key]
                for key in (
                    "token_ids",
                    "num_tokens",
                    "stop_reason",
                    "num_target_model_calls",
                    "total_verified_positions",
                    "num_draft_model_calls",
                    "rounds",
                )
                if key in data
            }
        return merged


class TableEntryIn(BaseModel):
    """One proposed table entry.

    ``context`` has length 1 for the draft bigram (the last token id,
    0..65 including BOS) and length 2 for the target trigram
    (``[prev2, prev1]``, each 0..65).  ``new_token_id`` is a generatable
    token in 0..64 (including EOS=64).  Several alternative key spellings
    (``new_token`` / ``value`` / ``ctx`` / ``context_token_id``) are
    accepted for convenience.
    """

    context: list[int] = Field(..., min_length=1, max_length=2)
    new_token_id: int = Field(..., ge=0, le=EOS_ID)

    @model_validator(mode="before")
    @classmethod
    def _normalize_entry(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "context" not in merged:
            for key in ("context_tokens", "ctx", "context_pair"):
                if key in merged:
                    merged["context"] = merged[key]
                    break
            else:
                if "context_token_id" in merged:
                    merged["context"] = [merged["context_token_id"]]
        if "new_token_id" not in merged:
            for key in ("new_token", "value", "replacement"):
                if key in merged:
                    merged["new_token_id"] = merged[key]
                    break
        ctx = merged.get("context")
        if isinstance(ctx, int):
            merged["context"] = [ctx]
        return merged

    @model_validator(mode="after")
    def _check_context_range(self) -> "TableEntryIn":
        for tok in self.context:
            if not 0 <= tok <= BOS_ID:
                raise ValueError(
                    f"context token id {tok} out of range [0, {BOS_ID}]"
                )
        return self


class ChangeSetIn(BaseModel):
    """A set of proposed entries for one table (one hypothetical patch).

    Entries can be given canonically as ``entries`` or compactly as
    ``changes`` mapping a context key (``"45"`` or ``"55,22"``) to the new
    token id.  Alternative top-level spellings (``id``/``name``,
    ``table``/``target_table``/``model``/``kind``, ``patches``/``items``)
    are accepted.
    """

    change_set_id: str = Field(..., min_length=1, max_length=128)
    label: str | None = Field(default=None, max_length=512)
    table: Literal["draft", "target"]
    entries: list[TableEntryIn] = Field(default_factory=list, max_length=4096)
    changes: dict[str, int] | list[Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_change_set(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "change_set_id" not in merged:
            for key in ("id", "name", "change_set", "patch_set_id"):
                if key in merged:
                    merged["change_set_id"] = merged[key]
                    break
        if "table" not in merged:
            for key in ("target_table", "table_name", "model", "kind", "weight_table"):
                if key in merged:
                    value = str(merged[key]).lower()
                    if value in ("draft-bigram", "draft_bigram", "draft"):
                        merged["table"] = "draft"
                    elif value in ("target-trigram", "target_trigram", "target"):
                        merged["table"] = "target"
                    else:
                        merged["table"] = value
                    break
        # Collect entries from every supported container spelling.
        entries = list(data.get("entries") or [])
        for key in ("patches", "items", "table_entries", "edits"):
            extra = data.get(key)
            if isinstance(extra, list):
                entries.extend(extra)
        compact = data.get("changes")
        if isinstance(compact, dict):
            for key, value in compact.items():
                entries.append(
                    {"context": _parse_context_key(str(key)), "new_token_id": int(value)}
                )
        elif isinstance(compact, list):
            entries.extend(compact)
        if entries:
            merged["entries"] = entries
        return merged

    @model_validator(mode="after")
    def _check_arity_and_nonempty(self) -> "ChangeSetIn":
        expected = 1 if self.table == "draft" else 2
        for entry in self.entries:
            if len(entry.context) != expected:
                raise ValueError(
                    f"table={self.table} entry context must have length {expected}, "
                    f"got {entry.context}"
                )
        if not self.entries:
            raise ValueError("change set must contain at least one entry")
        return self


class WeightChangeAnalysisRequest(BaseModel):
    analysis_id: str | None = Field(default=None, max_length=128)
    records: list[AnalysisRecordIn] = Field(..., min_length=1, max_length=128)
    change_sets: list[ChangeSetIn] = Field(..., min_length=1, max_length=32)

    @model_validator(mode="before")
    @classmethod
    def _alias_top_level_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "records" not in merged:
            for key in ("record_batch", "trial_records", "batch", "items"):
                if key in merged:
                    merged["records"] = merged[key]
                    break
        if "change_sets" not in merged:
            for key in ("proposals", "patch_sets", "patches", "change_sets",
                        "weight_changes", "modifications"):
                if key in merged:
                    merged["change_sets"] = merged[key]
                    break
        return merged


class RoundImpactOut(BaseModel):
    round_index: int
    round_number: int | None = None
    field_changes: list[dict[str, Any]] = Field(default_factory=list)
    prediction_changes: list[dict[str, Any]] = Field(default_factory=list)
    emitted_chunk_changed: bool = False


class RecordVerdictOut(BaseModel):
    record_id: str | None = None
    valid: bool
    invalid_reasons: list[str] = Field(default_factory=list)
    classification: Literal[
        "full_reuse",
        "reuse_with_completion",
        "rerun_required",
        "invalid",
    ]
    classification_zh: str
    would_change_response: bool
    earliest_affected_round_index: int | None = None
    earliest_affected_round_number: int | None = None
    earliest_response_change_round_index: int | None = None
    earliest_propagation_break_round_index: int | None = None
    round_impacts: list[RoundImpactOut] = Field(default_factory=list)
    completion: dict[str, Any] | None = None
    rerun_reason: str | None = None
    entry_effects: list[dict[str, Any]] = Field(default_factory=list)


class ChangeSetVerdictOut(BaseModel):
    change_set_id: str
    label: str | None = None
    table: Literal["draft", "target"]
    entries: list[dict[str, Any]]
    results: list[RecordVerdictOut]


class RecordValidityOut(BaseModel):
    record_id: str | None = None
    valid: bool
    invalid_reasons: list[str] = Field(default_factory=list)
    integrity_warnings: list[str] = Field(default_factory=list)


class WeightChangeAnalysisResponse(BaseModel):
    analysis_id: str
    method: str
    weights: dict[str, Any]
    summary: dict[str, Any]
    records: list[RecordValidityOut]
    matrix: dict[str, dict[str, str | None]]
    change_sets: list[ChangeSetVerdictOut]
