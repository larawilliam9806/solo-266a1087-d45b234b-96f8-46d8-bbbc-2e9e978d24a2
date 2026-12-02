"""Record-based weight-change impact analysis.

Before editing the fixed weight tables, the inference engineer submits a
batch of *retained trial records* (the original speculative-decoding request
and its full response, including per-round traces) together with several
candidate table patches ("change sets", each a set of draft-bigram or
target-trigram entries keyed by token context).

For every ``(change set, record)`` pair this module replays the retained
rounds against the **current online weights** (read-only; patched tables are
in-memory copies/overrides only) and classifies how much of the record can be
reused under the proposed change:

* ``full_reuse`` (完整沿用) -- the patch has no footprint on the record's
  trajectory; a fresh run would reproduce the exact recorded response.
* ``reuse_with_completion`` (沿用补全) -- the patch changes computed values
  or round-trace details, but never the actually emitted token chunks and
  never breaks round alignment.  The original generated sequence stays
  valid and the engine returns the counterfactual round trace / affected
  unused predictions as the "completion".
* ``rerun_required`` (连补全也得重跑) -- the perturbation reaches an emitted
  chunk at some round; the confirmed prefix then diverges from the prefix the
  later recorded rounds were built on, so the retained rounds cannot be
  locally repaired and a new decoding run is required.  The earliest
  affected / propagation-breaking round is reported.
* ``invalid`` (记录无效) -- the record is missing rounds or its rounds do not
  reconstruct the original generated sequence (or cannot be replayed with the
  online weights).  Such records are flagged independently and are not
  judged against any patch.

The analysis never calls :func:`app.decoding.speculative_decode` for the
submitted records and never mutates the loaded online tables.  The round
decision itself is shared with the decoder (:func:`app.decoding.decide_round`)
so the counterfactual rule is exactly the production rule.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .decoding import STOP_EOS, decide_round
from .models import (
    BOS_ID,
    EOS_ID,
    DraftModel,
    TargetModel,
    prediction_context_pairs,
    table_sha256,
)

# ---------------------------------------------------------------------------
# Verdict vocabulary (stable machine codes + Chinese labels for the UI/docs)
# ---------------------------------------------------------------------------

CLASS_FULL_REUSE = "full_reuse"
CLASS_REUSE_COMPLETED = "reuse_with_completion"
CLASS_RERUN_REQUIRED = "rerun_required"
CLASS_INVALID = "invalid"

CLASS_LABELS_ZH: dict[str, str] = {
    CLASS_FULL_REUSE: "完整沿用",
    CLASS_REUSE_COMPLETED: "沿用补全",
    CLASS_RERUN_REQUIRED: "需重跑",
    CLASS_INVALID: "记录无效",
}

CLASS_ORDER = (
    CLASS_FULL_REUSE,
    CLASS_REUSE_COMPLETED,
    CLASS_RERUN_REQUIRED,
    CLASS_INVALID,
)

DRAFT_TABLE = "draft"
TARGET_TABLE = "target"


class ImpactInputError(ValueError):
    """Raised when an analysis payload is structurally unusable."""


# ---------------------------------------------------------------------------
# Normalised patch / record views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchEntry:
    context: tuple[int, ...]
    new_token_id: int

    def to_dict(self) -> dict[str, Any]:
        return {"context": list(self.context), "new_token_id": self.new_token_id}


@dataclass(frozen=True)
class ChangeSet:
    change_set_id: str
    table: str
    entries: tuple[PatchEntry, ...]
    label: str | None = None


@dataclass
class RoundView:
    index: int
    prefix: list[int]
    generated_before: int
    k_requested: int
    candidates: list[int]          # recorded drafted tokens
    num_accepted: int              # recorded
    appended: list[int]            # recorded emitted chunk
    verified_positions: int
    base_preds: list[int]          # target predictions reconstructed online
    base_decision_appended: list[int]
    base_decision_accepted: int


@dataclass
class ReplayedRecord:
    record_id: str | None
    prompt: list[int]
    max_new_tokens: int
    gamma: int
    token_ids: list[int]
    stop_reason: str
    rounds: list[RoundView] = field(default_factory=list)
    valid: bool = True
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------


def parse_context_key(key: str) -> list[int]:
    """Parse a compact context key such as ``"45"`` or ``"55,22"``.

    Accepts ``"a,b"``, ``"a:b"``, ``"[a, b]"``, ``"(a b)"`` and friends.
    """
    text = str(key).strip()
    for ch in "[](){}":
        text = text.replace(ch, " ")
    for sep in (",", ":", ";", "/", "|"):
        text = text.replace(sep, " ")
    parts = [p for p in text.split() if p != ""]
    if not parts:
        raise ImpactInputError(f"无法解析 token 上下文键: {key!r}")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise ImpactInputError(f"上下文键 {key!r} 含非整数 token id") from exc


def _coerce_entry(raw: Any, table: str) -> PatchEntry:
    if isinstance(raw, Mapping):
        ctx = raw.get("context")
        if ctx is None:
            if "context_token_id" in raw and raw["context_token_id"] is not None:
                ctx = [raw["context_token_id"]]
            elif "context_pair" in raw and raw["context_pair"] is not None:
                ctx = list(raw["context_pair"])
            else:
                raise ImpactInputError(f"表项缺少 context: {raw!r}")
        new_token = raw.get("new_token_id", raw.get("new_token", raw.get("value")))
        if new_token is None:
            raise ImpactInputError(f"表项缺少 new_token_id: {raw!r}")
        ctx = [int(t) for t in ctx]
        new_token = int(new_token)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        # [context, new_token] with context itself a list/tuple or scalar
        if len(raw) == 2 and isinstance(raw[0], Sequence) and not isinstance(
            raw[0], (str, bytes)
        ):
            ctx = [int(t) for t in raw[0]]
            new_token = int(raw[1])
        elif len(raw) == 2 and all(isinstance(x, int) for x in raw):
            # ambiguous: for target a pair must be nested; treat as error
            ctx = [int(raw[0])]
            new_token = int(raw[1])
        else:
            raise ImpactInputError(f"无法识别的表项形式: {raw!r}")
    else:
        raise ImpactInputError(f"无法识别的表项形式: {raw!r}")

    expected_arity = 1 if table == DRAFT_TABLE else 2
    if len(ctx) != expected_arity:
        raise ImpactInputError(
            f"{table} 表项的 context 应有 {expected_arity} 个 token，实际 {len(ctx)}: {ctx!r}"
        )
    max_ctx = BOS_ID  # context rows/cols are 0..65 (BOS=65 is valid padding)
    for tok in ctx:
        if not 0 <= tok <= max_ctx:
            raise ImpactInputError(f"上下文 token id {tok} 越界 [0, {max_ctx}]")
    if not 0 <= new_token <= EOS_ID:  # table values are generatable 0..64
        raise ImpactInputError(f"拟改 token id {new_token} 越界 [0, {EOS_ID}]")
    return PatchEntry(context=tuple(ctx), new_token_id=new_token)


def normalize_change_set(raw: Mapping[str, Any]) -> ChangeSet:
    cs_id = raw.get("change_set_id") or raw.get("id") or raw.get("name")
    if cs_id is None:
        raise ImpactInputError("change_set 缺少 change_set_id")
    cs_id = str(cs_id)
    table = raw.get("table") or raw.get("target_table")
    if table not in (DRAFT_TABLE, TARGET_TABLE):
        raise ImpactInputError(
            f"change set {cs_id!r} 的 table 必须是 'draft' 或 'target'，得到 {table!r}"
        )
    entries_raw: list[Any] = list(raw.get("entries") or [])
    changes = raw.get("changes")
    if isinstance(changes, Mapping):
        for key, value in changes.items():
            entries_raw.append(
                {"context": parse_context_key(key), "new_token_id": int(value)}
            )
    elif isinstance(changes, Sequence) and not isinstance(changes, (str, bytes)):
        entries_raw.extend(changes)
    entries = tuple(_coerce_entry(e, table) for e in entries_raw)
    if not entries:
        raise ImpactInputError(f"change set {cs_id!r} 没有任何表项")
    label = raw.get("label")
    return ChangeSet(
        change_set_id=cs_id,
        table=table,
        entries=entries,
        label=str(label) if label is not None else None,
    )


def _extract_record_parts(
    rec: Mapping[str, Any],
) -> tuple[str | None, list[int], Any, Any, Mapping[str, Any]]:
    rid = rec.get("record_id") or rec.get("id")
    rid = str(rid) if rid is not None else None
    req = rec.get("request")
    if isinstance(req, Mapping):
        prompt = req.get("prompt_token_ids", rec.get("prompt_token_ids", []))
        cap = req.get("max_new_tokens", rec.get("max_new_tokens"))
        gamma = req.get(
            "max_positions_per_round", rec.get("max_positions_per_round", 4)
        )
    else:
        prompt = rec.get("prompt_token_ids", [])
        cap = rec.get("max_new_tokens")
        gamma = rec.get("max_positions_per_round", 4)
    resp = rec.get("response")
    if not isinstance(resp, Mapping):
        # Allow a flattened record: response fields live on the record itself.
        resp = rec if ("rounds" in rec or "token_ids" in rec) else {}
    return rid, list(prompt or []), cap, gamma, resp


# ---------------------------------------------------------------------------
# Integrity reconstruction of a retained record
# ---------------------------------------------------------------------------


def _replay_record(
    rec: Mapping[str, Any], draft: DraftModel, target: TargetModel
) -> ReplayedRecord:
    rid, prompt, cap_raw, gamma_raw, resp = _extract_record_parts(rec)
    reasons: list[str] = []
    warnings: list[str] = []

    try:
        cap = int(cap_raw)
    except (TypeError, ValueError):
        cap = -1
        reasons.append("缺少合法的 max_new_tokens")
    try:
        gamma = int(gamma_raw)
    except (TypeError, ValueError):
        gamma = 0
        reasons.append("缺少合法的 max_positions_per_round")

    if not isinstance(resp, Mapping) or not resp:
        reasons.append("缺少原始响应 response（含 token_ids 与 rounds）")
        return ReplayedRecord(
            record_id=rid, prompt=prompt, max_new_tokens=cap, gamma=gamma,
            token_ids=[], stop_reason="max_new_tokens", valid=False,
            reasons=reasons, warnings=warnings,
        )

    token_ids = [int(t) for t in resp.get("token_ids", [])]
    stop_reason = str(resp.get("stop_reason", ""))
    rounds_in = resp.get("rounds")
    if not isinstance(rounds_in, list):
        rounds_in = []
        reasons.append("响应缺少 rounds 轮次轨迹列表")

    for tok in prompt:
        if not 0 <= int(tok) <= EOS_ID:
            reasons.append(f"prompt token id {tok} 越界 [0, {EOS_ID}]")
            break
    for tok in token_ids:
        if not 0 <= tok <= EOS_ID:
            reasons.append(f"response token id {tok} 越界 [0, {EOS_ID}]")
            break
    if cap < 0 or cap > 512:
        reasons.append(f"max_new_tokens={cap_raw} 超出允许范围 [0, 512]")
    if not 1 <= gamma <= 64:
        reasons.append(f"max_positions_per_round={gamma_raw} 超出允许范围 [1, 64]")

    # Redundant counters are only warnings; the sequence/rounds are the data.
    if resp.get("num_tokens") is not None and int(resp["num_tokens"]) != len(token_ids):
        warnings.append(
            f"num_tokens={resp['num_tokens']} 与 token_ids 长度 {len(token_ids)} 不一致"
        )
    if resp.get("num_target_model_calls") is not None and int(
        resp["num_target_model_calls"]
    ) != len(rounds_in):
        warnings.append("num_target_model_calls 与 rounds 数量不一致")

    record = ReplayedRecord(
        record_id=rid,
        prompt=prompt,
        max_new_tokens=cap if cap >= 0 else 0,
        gamma=gamma if gamma >= 1 else 1,
        token_ids=token_ids,
        stop_reason=stop_reason or ("eos" if token_ids and token_ids[-1] == EOS_ID else "max_new_tokens"),
        warnings=warnings,
    )

    if cap == 0:
        if token_ids or rounds_in:
            reasons.append("max_new_tokens=0 的记录不应包含生成 token 或轮次")
        record.valid = not reasons
        record.reasons = reasons
        return record

    if cap < 0 or gamma < 1:
        record.valid = False
        record.reasons = reasons
        return record

    if not rounds_in:
        reasons.append("缺少轮次（rounds 为空），无法重建原生成序列")

    # The decisive reconstruction check: concatenated per-round emitted chunks
    # must be exactly the recorded token sequence.
    concatenated: list[int] = []
    for rr in rounds_in:
        if isinstance(rr, Mapping):
            concatenated.extend(int(t) for t in rr.get("appended_token_ids", []))
    if concatenated != token_ids:
        reasons.append(
            "各轮 appended_token_ids 拼接结果与 response.token_ids 不一致"
            "（存在缺轮、轮次缺失或轮次拼不出原生成序列）"
        )

    # Replay every round with the CURRENT online target table and the exact
    # production round rule.  This verifies the retained trace is a faithful
    # record of the online weights and reconstructs the hidden preds array.
    generated_before = 0
    prefix = list(prompt)
    total_verified = 0
    base_total_verified = int(resp.get("total_verified_positions") or 0)
    for expected_index, rr in enumerate(rounds_in):
        if not isinstance(rr, Mapping):
            reasons.append(f"第 {expected_index} 个轮次不是对象")
            continue
        idx = rr.get("round_index")
        try:
            idx_i = int(idx)
        except (TypeError, ValueError):
            reasons.append(f"轮次缺少合法 round_index: {idx!r}")
            continue
        if idx_i != expected_index:
            reasons.append(
                f"round_index 不连续：位置 {expected_index} 的轮次 round_index={idx_i}，"
                "疑似缺轮或轮次顺序被破坏"
            )
        c = [int(t) for t in rr.get("drafted_token_ids", [])]
        a_rec = int(rr.get("num_accepted", -1))
        app_rec = [int(t) for t in rr.get("appended_token_ids", [])]
        vpos = int(rr.get("verified_positions", -1))

        if not c:
            reasons.append(f"round {idx_i}: drafted_token_ids 为空")
            continue
        if not 0 <= a_rec <= len(c):
            reasons.append(
                f"round {idx_i}: num_accepted={a_rec} 不在 [0, {len(c)}] 内"
            )
        if vpos != len(c):
            reasons.append(
                f"round {idx_i}: verified_positions={vpos} 与起草长度 {len(c)} 不一致"
            )
        remaining = cap - generated_before
        k_requested = min(gamma, max(remaining, 0))
        if len(c) > k_requested:
            reasons.append(
                f"round {idx_i}: 起草 {len(c)} 位超过该轮预算 k={k_requested}"
            )

        base_preds = [int(p) for p in target.batch_next(prefix, c)]
        decision = decide_round(c, base_preds, generated_before, cap)

        if decision.appended != app_rec:
            reasons.append(
                f"round {idx_i}: 用线上原权重回放得到 appended={decision.appended}，"
                f"留存 appended={app_rec}，轮次无法重建原生成序列"
            )
        if decision.num_accepted != a_rec:
            reasons.append(
                f"round {idx_i}: 线上回放 num_accepted={decision.num_accepted} "
                f"与留存 {a_rec} 不一致"
            )

        # Draft trace cross-check (warning only: the emitted sequence is still
        # reconstructable from the target-verified appended chunks).
        base_draft_c = draft.draft(prefix, k_requested)
        if base_draft_c != c:
            warnings.append(
                f"round {idx_i}: 留存草稿 {c} 与线上 draft 表从该前缀起草的结果 "
                f"{base_draft_c} 不一致（记录可能来自其他草稿权重/参数）"
            )

        record.rounds.append(
            RoundView(
                index=idx_i,
                prefix=list(prefix),
                generated_before=generated_before,
                k_requested=k_requested,
                candidates=c,
                num_accepted=a_rec,
                appended=app_rec,
                verified_positions=vpos,
                base_preds=base_preds,
                base_decision_appended=decision.appended,
                base_decision_accepted=decision.num_accepted,
            )
        )
        generated_before += len(app_rec)
        prefix.extend(app_rec)
        total_verified += len(c)

    if base_total_verified and base_total_verified != total_verified:
        warnings.append(
            f"total_verified_positions={base_total_verified} 与逐轮求和 "
            f"{total_verified} 不一致"
        )

    # Stop-reason cross-check.
    expected_stop = STOP_EOS if token_ids and token_ids[-1] == EOS_ID else "max_new_tokens"
    if stop_reason and stop_reason != expected_stop:
        warnings.append(
            f"stop_reason={stop_reason} 与 token_ids 末尾 "
            f"({'EOS' if expected_stop == 'eos' else '非 EOS/长度上限'}) 不一致，"
            f"按 {expected_stop} 口径分析"
        )

    record.valid = not reasons
    record.reasons = reasons
    return record


# ---------------------------------------------------------------------------
# Counterfactual round evaluation
# ---------------------------------------------------------------------------


def _draft_with_overrides(
    base_draft: DraftModel,
    prefix: Sequence[int],
    k: int,
    overrides: Mapping[int, int],
) -> list[int]:
    """Re-run the bigram draft walk for one round with draft entries patched."""
    out: list[int] = []
    seq = list(prefix)
    for _ in range(k):
        ctx = seq[-1] if seq else BOS_ID
        tok = int(overrides.get(ctx, base_draft.table[ctx]))
        out.append(tok)
        seq.append(tok)
        if tok == EOS_ID:  # drafting stops early on EOS, exactly like production
            break
    return out


def _usage_for_prediction(rv: RoundView, position: int, cap: int) -> tuple[str, str]:
    """Classify whether a reconstructed verification prediction is consumed."""
    a = rv.num_accepted
    if position < a:
        return (
            "used_acceptance_check",
            "该预测参与逐位接受比对；其值改变会改变接受前缀",
        )
    if position == a:
        if rv.generated_before + a >= cap:
            return (
                "unused_length_cap",
                "纠正/bonus 槽位因 max_new_tokens 剩余预算不足而没有发出",
            )
        if len(rv.candidates) == a and rv.candidates[-1] == EOS_ID:
            return (
                "unused_eos_truncation",
                "整轮候选全接受且末位是 EOS；追加的 bonus 被首个 EOS 截断，未发出",
            )
        return (
            "used_correction",
            "该预测是首个分歧位置的纠正 token（或全中时的 bonus），会写入响应",
        )
    return (
        "unused_after_divergence",
        "位于首个分歧位置之后的批量核验预测；接受规则不读取，属分歧后丢弃位置",
    )


def _field_changes(old_trace: Mapping[str, Any], new_trace: Mapping[str, Any]) -> list[dict]:
    changes: list[dict] = []
    for field in (
        "drafted_token_ids",
        "num_accepted",
        "appended_token_ids",
        "verified_positions",
    ):
        old = old_trace[field]
        new = new_trace[field]
        if old != new:
            changes.append({"field": field, "old": old, "new": new})
    return changes


def _entry_effects(rp: ReplayedRecord, cs: ChangeSet, draft: DraftModel, target: TargetModel) -> list[dict]:
    effects: list[dict] = []
    if cs.table == DRAFT_TABLE:
        visited: set[int] = set()
        for rv in rp.rounds:
            # draft consultation context at step j = prefix last (j=0) or c[j-1]
            visited.add(rv.prefix[-1] if rv.prefix else BOS_ID)
            visited.update(rv.candidates[:-1])
        for e in cs.entries:
            ctx = e.context[0]
            effects.append(
                {
                    "context": list(e.context),
                    "current_token_id": int(draft.table[ctx]),
                    "new_token_id": e.new_token_id,
                    "appears_in_recorded_trajectory": ctx in visited,
                }
            )
    else:
        cells: set[tuple[int, int]] = set()
        for rv in rp.rounds:
            cells.update(prediction_context_pairs(rv.prefix, rv.candidates))
        for e in cs.entries:
            pair = (e.context[0], e.context[1])
            effects.append(
                {
                    "context": list(e.context),
                    "current_token_id": int(target.table[pair[0], pair[1]]),
                    "new_token_id": e.new_token_id,
                    "appears_in_recorded_trajectory": pair in cells,
                }
            )
    return effects


def _invalid_verdict(rp: ReplayedRecord, cs: ChangeSet) -> dict[str, Any]:
    return {
        "record_id": rp.record_id,
        "valid": False,
        "invalid_reasons": list(rp.reasons),
        "classification": CLASS_INVALID,
        "classification_zh": CLASS_LABELS_ZH[CLASS_INVALID],
        "would_change_response": False,
        "earliest_affected_round_index": None,
        "earliest_affected_round_number": None,
        "earliest_response_change_round_index": None,
        "earliest_propagation_break_round_index": None,
        "round_impacts": [],
        "completion": None,
        "rerun_reason": None,
        "entry_effects": [],
    }


def analyze_one(
    rp: ReplayedRecord,
    cs: ChangeSet,
    draft: DraftModel,
    target: TargetModel,
) -> dict[str, Any]:
    """Judge one valid retained record against one change set."""
    cap = rp.max_new_tokens

    # Patched tables are throwaway copies/overrides; online tables are never
    # mutated (the route holds the service-wide loaded models).
    patched_target: TargetModel | None = None
    draft_overrides: dict[int, int] = {}
    if cs.table == TARGET_TABLE:
        patched_table = target.table.copy()
        for e in cs.entries:
            patched_table[e.context[0], e.context[1]] = np.uint8(e.new_token_id)
        patched_target = TargetModel(table=patched_table)
    else:
        for e in cs.entries:
            draft_overrides[e.context[0]] = e.new_token_id

    impacts: list[dict[str, Any]] = []
    counterfactual_rounds: list[dict[str, Any]] = []
    break_index: int | None = None

    for rv in rp.rounds:
        old_trace = {
            "drafted_token_ids": rv.candidates,
            "num_accepted": rv.num_accepted,
            "appended_token_ids": rv.appended,
            "verified_positions": rv.verified_positions,
        }

        prediction_changes: list[dict[str, Any]] = []
        if cs.table == DRAFT_TABLE:
            new_candidates = _draft_with_overrides(
                draft, rv.prefix, rv.k_requested, draft_overrides
            )
            preds_new = [
                int(p) for p in target.batch_next(rv.prefix, new_candidates)
            ]
            decision = decide_round(
                new_candidates, preds_new, rv.generated_before, cap
            )
        else:
            assert patched_target is not None
            new_candidates = list(rv.candidates)
            preds_new = [
                int(p)
                for p in patched_target.batch_next(rv.prefix, new_candidates)
            ]
            decision = decide_round(
                new_candidates, preds_new, rv.generated_before, cap
            )
            pairs = prediction_context_pairs(rv.prefix, new_candidates)
            for i, (old_p, new_p) in enumerate(zip(rv.base_preds, preds_new)):
                if old_p != new_p:
                    usage, usage_note = _usage_for_prediction(rv, i, cap)
                    prediction_changes.append(
                        {
                            "position": i,
                            "context": list(pairs[i]),
                            "old_prediction": old_p,
                            "new_prediction": new_p,
                            "usage": usage,
                            "usage_note": usage_note,
                        }
                    )

        new_trace = {
            "drafted_token_ids": decision.candidates,
            "num_accepted": decision.num_accepted,
            "appended_token_ids": decision.appended,
            "verified_positions": len(decision.candidates),
        }
        field_changes = _field_changes(old_trace, new_trace)
        chunk_changed = decision.appended != rv.appended

        counterfactual_rounds.append(
            {
                "round_index": rv.index,
                "drafted_token_ids": list(decision.candidates),
                "num_accepted": decision.num_accepted,
                "appended_token_ids": list(decision.appended),
                "verified_positions": len(decision.candidates),
            }
        )

        if field_changes or prediction_changes:
            impacts.append(
                {
                    "round_index": rv.index,
                    "round_number": rv.index + 1,
                    "field_changes": field_changes,
                    "prediction_changes": prediction_changes,
                    "emitted_chunk_changed": chunk_changed,
                }
            )

        if chunk_changed:
            # The counterfactual emitted chunk differs from the retained one:
            # the next recorded round starts from the old confirmed prefix and
            # can no longer be aligned to this counterfactual trajectory.
            break_index = rv.index
            break

    entry_effects = _entry_effects(rp, cs, draft, target)

    if break_index is not None:
        first_impact = impacts[0]["round_index"] if impacts else break_index
        first_response_change = next(
            (
                imp["round_index"]
                for imp in impacts
                if imp["field_changes"]
            ),
            break_index,
        )
        break_impact = next(imp for imp in impacts if imp["round_index"] == break_index)
        changed_fields = ", ".join(
            f"{c['field']}: {c['old']} -> {c['new']}"
            for c in break_impact["field_changes"]
        ) or "预测值变化"
        return {
            "record_id": rp.record_id,
            "valid": True,
            "invalid_reasons": [],
            "classification": CLASS_RERUN_REQUIRED,
            "classification_zh": CLASS_LABELS_ZH[CLASS_RERUN_REQUIRED],
            "would_change_response": True,
            "earliest_affected_round_index": first_impact,
            "earliest_affected_round_number": first_impact + 1,
            "earliest_response_change_round_index": first_response_change,
            "earliest_propagation_break_round_index": break_index,
            "round_impacts": impacts,
            "completion": None,
            "rerun_reason": (
                f"第 {break_index + 1} 轮（round_index={break_index}）在拟改权重下"
                f"发出的轮次结果发生变化（{changed_fields}）；该轮之后的留存轮次以旧"
                "确认前缀为起点，无法与新轨迹逐轮对齐，仅凭留存记录不能补全新轮次，"
                "需对该记录重跑投机解码。"
            ),
            "entry_effects": entry_effects,
        }

    if not impacts:
        return {
            "record_id": rp.record_id,
            "valid": True,
            "invalid_reasons": [],
            "classification": CLASS_FULL_REUSE,
            "classification_zh": CLASS_LABELS_ZH[CLASS_FULL_REUSE],
            "would_change_response": False,
            "earliest_affected_round_index": None,
            "earliest_affected_round_number": None,
            "earliest_response_change_round_index": None,
            "earliest_propagation_break_round_index": None,
            "round_impacts": [],
            "completion": None,
            "rerun_reason": None,
            "entry_effects": entry_effects,
        }

    first_impact = impacts[0]["round_index"]
    first_response_change = next(
        (imp["round_index"] for imp in impacts if imp["field_changes"]),
        None,
    )
    total_verified = sum(r["verified_positions"] for r in counterfactual_rounds)
    total_draft_calls = sum(len(r["drafted_token_ids"]) for r in counterfactual_rounds)
    completion = {
        "mode": "record_replay_counterfactual",
        "reused_token_ids": list(rp.token_ids),
        "reused_stop_reason": rp.stop_reason,
        "counterfactual_response": {
            "token_ids": list(rp.token_ids),
            "num_tokens": len(rp.token_ids),
            "stop_reason": rp.stop_reason,
            "num_target_model_calls": len(counterfactual_rounds),
            "total_verified_positions": total_verified,
            "num_draft_model_calls": total_draft_calls,
        },
        "counterfactual_rounds": counterfactual_rounds,
        "note": (
            "所有轮次的实际追加序列与留存记录一致（生成响应可直接沿用）；"
            "此处给出拟改权重下逐轮反事实轨迹与受影响的未用预测，作为记录补全，"
            "无需重跑解码。"
        ),
    }
    return {
        "record_id": rp.record_id,
        "valid": True,
        "invalid_reasons": [],
        "classification": CLASS_REUSE_COMPLETED,
        "classification_zh": CLASS_LABELS_ZH[CLASS_REUSE_COMPLETED],
        "would_change_response": first_response_change is not None,
        "earliest_affected_round_index": first_impact,
        "earliest_affected_round_number": first_impact + 1,
        "earliest_response_change_round_index": first_response_change,
        "earliest_propagation_break_round_index": None,
        "round_impacts": impacts,
        "completion": completion,
        "rerun_reason": None,
        "entry_effects": entry_effects,
    }


# ---------------------------------------------------------------------------
# Batch entry point
# ---------------------------------------------------------------------------


def analyze_batch(
    payload: Mapping[str, Any],
    draft: DraftModel,
    target: TargetModel,
) -> dict[str, Any]:
    """Analyse a batch of retained records against several change sets.

    ``payload`` is the parsed JSON request::

        {"records": [{"record_id", "request": {...}, "response": {...}}],
         "change_sets": [{"change_set_id", "table", "entries": [...]}]}

    Returns a JSON-serialisable verdict matrix.  The supplied ``draft`` /
    ``target`` are the service's live online models and are only read.
    """
    records_raw = payload.get("records")
    sets_raw = payload.get("change_sets")
    if not isinstance(records_raw, Sequence) or isinstance(records_raw, (str, bytes)) or not records_raw:
        raise ImpactInputError("records 必须是非空列表")
    if not isinstance(sets_raw, Sequence) or isinstance(sets_raw, (str, bytes)) or not sets_raw:
        raise ImpactInputError("change_sets 必须是非空列表")

    change_sets = [normalize_change_set(cs) for cs in sets_raw]
    replayed = [_replay_record(rec, draft, target) for rec in records_raw]

    analysis_id = str(payload.get("analysis_id") or f"wca-{uuid.uuid4().hex[:12]}")

    record_validity = [
        {
            "record_id": rp.record_id,
            "valid": rp.valid,
            "invalid_reasons": list(rp.reasons),
            "integrity_warnings": list(rp.warnings),
        }
        for rp in replayed
    ]

    matrix: dict[str, dict[str, str | None]] = {}
    change_set_out: list[dict[str, Any]] = []
    counts: dict[str, int] = {c: 0 for c in CLASS_ORDER}
    invalid_ids: list[str | None] = []

    for cs in change_sets:
        matrix[cs.change_set_id] = {}
        results: list[dict[str, Any]] = []
        for rp in replayed:
            if rp.valid:
                verdict = analyze_one(rp, cs, draft, target)
            else:
                verdict = _invalid_verdict(rp, cs)
                if rp.record_id not in invalid_ids:
                    invalid_ids.append(rp.record_id)
            results.append(verdict)
            matrix[cs.change_set_id][rp.record_id or f"index-{len(results) - 1}"] = (
                verdict["classification"]
            )
            counts[verdict["classification"]] += 1

        change_set_out.append(
            {
                "change_set_id": cs.change_set_id,
                "label": cs.label,
                "table": cs.table,
                "entries": [e.to_dict() for e in cs.entries],
                "results": results,
            }
        )

    return {
        "analysis_id": analysis_id,
        "method": "retained-record counterfactual replay (no decoding re-run)",
        "weights": {
            "draft_file": "draft_bigram.npy",
            "target_file": "target_trigram.npy",
            "draft_sha256": table_sha256(draft.table),
            "target_sha256": table_sha256(target.table),
            "online_weights_unchanged": True,
            "note": "判定基于线上原权重的只读回放；拟改表项仅作用于内存副本/覆盖，"
            "服务继续使用原权重。",
        },
        "summary": {
            "num_records": len(replayed),
            "num_change_sets": len(change_sets),
            "total_verdicts": len(replayed) * len(change_sets),
            "counts": {c: counts[c] for c in CLASS_ORDER},
            "invalid_record_ids": invalid_ids,
        },
        "records": record_validity,
        "matrix": matrix,
        "change_sets": change_set_out,
    }
