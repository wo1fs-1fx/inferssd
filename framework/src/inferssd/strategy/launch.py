"""The strategy step of a typed launch's resolution.

The resolver asks four facts: the machine characteristics, the engine's facts
of the model, the key of the drive holding the model and the runtime facts. A live
launch reads them on this host; a recorded dry-run takes them from its host
facts. The strategy fills only settings and thread pool fields the user left
unset, and its receipt records what it chose, what the user's values replaced
and what it left out to agree with them.

Where the model is published with an MTP head, the strategy also derives the
launch that drafts with it, from the engine's facts of the model with the head
loaded, has the engine measure that launch's decode steps once, and launches
with the head only where drafting can be faster on this machine
(inferssd.strategy.drafting).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Union, cast

from inferssd.configuration.settings import Snapshot
from inferssd.launch.types import State, Threads
from inferssd.machine.characteristics import loads
from inferssd.strategy.derive import Strategy, derive, tier_backends
from inferssd.strategy.drafting import drafting, routed_ms
from inferssd.strategy.estimate import Estimate, decode_estimate, tier_gpu
from inferssd.strategy.inputs import ModelFacts, cuda_device_order, runtime_facts_from, visible_gpus
from inferssd.strategy.merge import apply, server_arguments


@dataclass(frozen=True)
class Planned:
    """The settings and thread pools to launch with, extra server arguments and the receipt."""

    settings: Snapshot
    threads: Threads
    server_args: tuple[str, ...]
    receipt: dict[str, object]
    # A derived strategy lets the engine prefill a prompt in one pass (-b and -ub as large as the
    # context); a skipped one leaves the launch's sizes.
    one_pass: bool = False
    # the draft model or MTP head the server drafts with: a file path, "" for an embedded NextN
    # block in the model's own shards, or None without one
    draft_head: Optional[str] = None
    # True when draft_head is an MTP shard carrying routed experts that belong in expert.source.
    draft_is_expert_source: bool = True


# The draft tokens a step verifies at most with an MTP head; the server drafts the length that pays.
DRAFT_MAX = 3
# Upper bound for parallel paired drafters when the model does not report a smaller block bound.
PAIRED_DRAFT_MAX = 16
# Maximum required mean draft acceptance fraction (accepted / n) for admitting a draft head.
# Requiring > 88% mean acceptance across speculative steps yields negative net speedup in practice
# once acceptance variance, expert-cache displacement, and adaptive reprobe overhead are included.
MAX_BREAKEVEN_ACCEPTANCE = 0.88


@dataclass(frozen=True)
class DraftCandidate:
    """One drafter discovered for a launch: its path ("" for an embedded MTP block) and mode."""

    head: str
    parallel: bool = False


@dataclass(frozen=True)
class DraftHead:
    """The drafters published with a launch's model: how the strategy finds candidates, reads the
    model's facts with each loaded and has the engine measure a launch that drafts with it."""

    find: Callable[[], Sequence[DraftCandidate]]
    # the model's facts with the candidate loaded, or why the engine read none
    facts: Callable[[DraftCandidate], Union[ModelFacts, str]]
    # the engine's decode probe of a launch that drafts with its head
    # (inferssd.engine.decode_steps), or why it measured nothing
    measure: Callable[[Planned], Union[Mapping[str, Any], str]]


# The server's speculative decoding options: a user who sets one decides it all.
SPEC_OPTIONS = ("--spec-", "-md", "--model-draft", "--draft")


def user_speculates(extra: Sequence[str], environment: Mapping[str, str]) -> bool:
    return any(argument.split("=", 1)[0].startswith(SPEC_OPTIONS) for argument in extra) or any(
        key.startswith("LLAMA_ARG_SPEC") for key in environment
    )


def plan(
    s: State,
    platform: str,
    memory: int,
    paths: Sequence[str],
    model_facts: Callable[[], ModelFacts],
    settings: Snapshot,
    threads: Threads,
    gpu_backends: Optional[tuple[str, ...]] = None,
    placement: Sequence[str] = (),
    *,
    fit_layers: bool = False,
    draft_head: Optional[DraftHead] = None,
) -> Planned:
    """SETTINGS and the user's THREADS completed by the strategy for this launch.

    MODEL_FACTS reads the model's facts when a strategy needs them. MEMORY is
    the launch's memory budget: it is the strategy's budget and bounds the
    memory available to it. GPU_BACKENDS are the engine's, None when unknown.
    Without characteristics, or when no strategy can be derived from them, the
    launch keeps its inputs and the receipt names why. DRAFT_HEAD finds all
    eligible drafters (MTP heads and paired companions) published with the
    model. Unless the user configures speculative decoding, the launch measures
    each eligible candidate and drafts with the lowest-cost one that can beat
    plain decoding on this machine, its memory counted; the server's adaptive
    slot policy then chooses the runtime draft length within the model's block
    bound, down to none.
    """

    def skipped(reason: str) -> Planned:
        s.emit("inferssd launch: no launch strategy: " + reason + "\n", "stderr")
        return Planned(settings, threads, (), {"skipped": reason})

    text = s.value("machine_characteristics")
    if text is None:
        return skipped("no machine characteristics")
    characteristics = loads(cast(str, text))
    model = model_facts()
    key = cast(Optional[str], s.value("model_drive_key", *paths))
    backends = tier_backends(gpu_backends, characteristics) if model.experts is not None else []
    runtime = runtime_facts_from(s.value("runtime_facts", *backends))
    if runtime.cuda_uuids is None:
        # Legacy recordings kept memory readings and the unmasked native profile.
        order = cuda_device_order(characteristics, s.env.get("CUDA_DEVICE_ORDER"))
        visible = visible_gpus(list(enumerate(order)), s.env.get("CUDA_VISIBLE_DEVICES"))
        runtime = replace(runtime, cuda_uuids=tuple(uuid for _, uuid in visible))
    available = runtime.available_bytes
    runtime = replace(
        runtime,
        available_bytes=None if available is None else min(available, memory),
        memory_budget_bytes=memory,
        gpu_backends=gpu_backends,
    )
    # Placement must use the reserve the native context will actually receive.
    reserve = settings.at("vram.reserve_mib")

    def derived(facts: ModelFacts) -> Strategy:
        return derive(
            characteristics,
            facts,
            runtime,
            platform,
            model_drive_key=key,
            vram_reserve_mib=cast(int, reserve.value) if reserve.origin != "default" else None,
            force_unified="GGML_CUDA_ENABLE_UNIFIED_MEMORY" in s.env,
            fit_layers=fit_layers,
        )

    try:
        strategy = derived(model)
    except ValueError as error:
        return skipped(str(error))

    def planned(
        strategy: Strategy,
        note: Optional[str] = None,
        head: Optional[str] = None,
        *,
        extra_notes: Sequence[str] = (),
        draft_is_expert_source: bool = True,
    ) -> Planned:
        added = tuple(extra_notes) + ((note,) if note is not None else ())
        if added:
            strategy = replace(strategy, notes=strategy.notes + added)
        applied = apply(strategy, settings, threads)
        arguments = server_arguments(strategy, (*placement, *s.inputs.extra), s.env)
        pairs = strategy.server_args
        yielded = [option for option in pairs[::2] if option not in arguments[::2]]
        kept = list(applied.kept) + ["server " + option for option in yielded]
        left = set(kept) | set(applied.dropped)
        pools = {
            name: getattr(applied.threads, name)
            for name in ("decode", "batch", "cpus", "decode_cpus")
            if getattr(strategy.threads, name) and "threads." + name not in left
        }
        receipt: dict[str, object] = {
            "inputs": {
                "characteristics_sha256": strategy.inputs.characteristics_sha256,
                "model_paths": list(strategy.inputs.model_paths),
                "model_drive": key,
                "platform": strategy.inputs.platform,
            },
            "chosen": {
                "settings": {
                    name: {"value": choice.value_text, "reason": choice.reason}
                    for name, choice in strategy.settings.items()
                    if name not in left
                },
                "threads": {
                    name: list(value) if name.endswith("cpus") else value
                    for name, value in pools.items()
                },
                "server_args": list(arguments),
            },
            "kept": kept,
            "dropped": list(applied.dropped),
            "notes": list(strategy.notes),
        }
        # One pass a prompt saves the weight reads a pass makes: a model with routed experts reads
        # the experts each pass routes to; one without them reads none of its weights a pass.
        return Planned(
            applied.settings,
            applied.threads,
            arguments,
            receipt,
            one_pass=model.experts is not None,
            draft_head=head,
            draft_is_expert_source=draft_is_expert_source,
        )

    candidates = tuple(draft_head.find()) if draft_head is not None else ()
    if draft_head is None or not candidates:
        return planned(strategy)
    if user_speculates(s.inputs.extra, s.env):
        return planned(strategy, "draft head: the user configures speculative decoding")

    def estimated(priced: ModelFacts) -> Estimate:
        # Facts recorded without what a token reads whole keep every dense byte resident.
        read = priced.dense_bytes if priced.dense_read_bytes is None else priced.dense_read_bytes
        return decode_estimate(characteristics, priced, read, runtime, platform, key)

    plain = estimated(model)
    plain_ms = routed_ms(plain)
    rejections: list[str] = []
    # (cost_ms, label, drafted_strategy, head, expert_source, win_note)
    admitted: list[tuple[float, str, Strategy, str, bool, str]] = []

    for candidate in candidates:
        head = candidate.head
        label = head or "embedded"
        facts = draft_head.facts(candidate)
        if isinstance(facts, str):
            rejections.append(f"draft head: {label} left out; the engine read no facts: {facts}")
            continue
        if not candidate.parallel and facts.draft_layers < 1:
            rejections.append(f"draft head: {label} left out; the model loaded no draft layer")
            continue
        # The launch with the drafter is derived as any launch is, from the model's facts with it:
        # its tensors take memory, and an MTP head's routed layer shares the expert caches.
        try:
            drafted = derived(facts)
        except ValueError as error:
            rejections.append(f"draft head: {label} left out; {error}")
            continue
        if candidate.parallel:
            spec_type = facts.draft_spec_type or "draft-dflash"
            bound = facts.draft_max_tokens or PAIRED_DRAFT_MAX
            max_tokens = min(bound, PAIRED_DRAFT_MAX)
            expert_source = False
        else:
            spec_type = "draft-mtp"
            max_tokens = DRAFT_MAX
            expert_source = True
        drafting_args: tuple[str, ...] = ("--spec-type", spec_type)
        if head:
            drafting_args += ("--spec-draft-model", head)
        drafting_args += ("--spec-draft-n-max", str(max_tokens))
        drafted = replace(
            drafted,
            server_args=drafted.server_args + drafting_args,
            notes=drafted.notes + (f"draft head: {label}, drafts of up to {max_tokens} tokens",),
        )
        measured = draft_head.measure(
            planned(drafted, head=head, draft_is_expert_source=expert_source)
        )
        if isinstance(measured, str):
            rejections.append(f"draft head: {label} left out; its decode probe failed: {measured}")
            continue
        if measured["draft"] is None:
            rejections.append(f"draft head: {label} left out; its decode probe timed no draft")
            continue

        # Both launches' routed experts are priced alike, before inference; the dense work is
        # measured. When every target probe row has sink_ms == 0, every target routed layer ran
        # natively inside the GPU graph so dense_ms already includes the target's routed experts;
        # if the tail draft layer itself still ran on the CPU sink (draft["sink_ms"] > 0), charge
        # the full measured draft step time so its sink cost is not dropped.
        loaded = estimated(facts)
        rows = measured["rows"][: max_tokens + 1]
        target_gpu_homed = all(row["sink_ms"] == 0 for row in rows)
        draft_gpu_homed = measured["draft"]["sink_ms"] == 0
        all_gpu_homed = target_gpu_homed and draft_gpu_homed
        probe_plain_ms = None if target_gpu_homed else plain_ms
        head_ms = None if target_gpu_homed else routed_ms(loaded)
        draft_step_ms = (
            measured["draft"]["ms"]
            if target_gpu_homed and not draft_gpu_homed
            else measured["draft"]["dense_ms"]
        )
        layers = facts.experts.layers if facts.experts is not None else 0
        draft_layers = 0 if candidate.parallel else facts.draft_layers
        raw_dense = [row["dense_ms"] for row in rows]
        # Enforce a monotonic lower envelope so a cold lower-row outlier (D(1) > D(k)) cannot
        # fabricate fake per-token dense savings; keep the raw measured timings in logs below.
        effective_dense = [min(raw_dense[i:]) for i in range(len(raw_dense))]
        choice = drafting(
            effective_dense,
            draft_step_ms,
            probe_plain_ms,
            head_ms,
            layers,
            draft_layers,
            parallel=candidate.parallel,
        )
        if all_gpu_homed:
            experts = "routed experts homed natively on GPU and included in measured step times"
        elif target_gpu_homed:
            experts = (
                "target routed experts homed natively on GPU and included in measured step times; "
                "draft step includes its CPU-sink routed experts"
            )
        elif probe_plain_ms is None or head_ms is None:
            reason = plain.detail if probe_plain_ms is None else loaded.detail
            experts = f"routed experts unpriced ({reason}), so the dense work alone is compared"
        else:
            experts = (
                f"routed experts {probe_plain_ms:.2f} ms a token without the head, "
                f"{head_ms:.2f} ms with it over {layers} routed layers, "
                f"{draft_layers} of them the head's"
            )
        numbers = (
            f"dense ms of a step of 1 to {len(rows)} rows "
            + ", ".join(f"{row['dense_ms']:.2f}" for row in rows)
            + f" and of a draft {draft_step_ms:.2f}, measured with the head loaded "
            "(its one-row step stands for the launch without the head, which would save only the "
            f"cache writes the head adds to it); {experts}"
        )
        if not target_gpu_homed:
            homes = measured.get("homes")
            if homes is not None:
                if homes["held"] < homes["target"] and homes["plain_target_fits"]:
                    rejections.append(
                        f"draft head: {label} left out; loading it breaks full GPU homing of the "
                        f"target model's routed experts ({homes['held']}/{homes['target']} held); "
                        + numbers
                    )
                    continue
            else:
                gpu, gpu_room, _ = tier_gpu(characteristics, runtime, 0)
                if gpu is not None and model.experts is not None and facts.experts is not None:
                    plain_bytes = model.dense_bytes + model.experts.routed_bytes
                    loaded_bytes = facts.dense_bytes + facts.experts.routed_bytes
                    if plain_bytes <= gpu_room < loaded_bytes:
                        rejections.append(
                            f"draft head: {label} left out; loading it breaks full GPU homing of "
                            f"the target model's routed experts ({plain_bytes / (1 << 30):.2f} GiB "
                            f"plain vs {loaded_bytes / (1 << 30):.2f} GiB loaded for "
                            f"{gpu_room / (1 << 30):.2f} GiB VRAM); " + numbers
                        )
                        continue
        best_breakeven: Optional[float] = None
        if choice.length is not None:
            be_values = [
                be
                for n, cost_n in enumerate(choice.costs_ms, start=1)
                if cost_n < choice.plain_ms and (be := choice.breakeven_acceptance(n)) is not None
            ]
            if be_values:
                best_breakeven = min(be_values)
        if choice.length is None:
            least = min(choice.costs_ms, default=None)
            rejections.append(
                f"draft head: {label} left out; no draft length costs less than the "
                f"{choice.plain_ms:.2f} ms a token without it"
                + (f" (the least, all accepted: {least:.2f} ms)" if least is not None else "")
                + "; "
                + numbers
            )
        elif best_breakeven is not None and best_breakeven > MAX_BREAKEVEN_ACCEPTANCE:
            limit_pct = MAX_BREAKEVEN_ACCEPTANCE * 100
            rejections.append(
                f"draft head: {label} left out; requires {best_breakeven * 100:.1f}% mean draft "
                f"acceptance to break even (above {limit_pct:.0f}% threshold); " + numbers
            )
        else:
            cost = choice.costs_ms[choice.length - 1]
            win_note = (
                f"draft head: loaded; drafting {choice.length} a step, all accepted, costs "
                f"{cost:.2f} ms a token against {choice.plain_ms:.2f} ms without it; " + numbers
            )
            admitted.append((cost, label, drafted, head, expert_source, win_note))

    if admitted:
        best_index = min(range(len(admitted)), key=lambda i: admitted[i][0])
        best_cost, best_label, best_drafted, best_head, best_expert_source, win_note = admitted[
            best_index
        ]
        other_notes = list(rejections)
        for index, (cost, label, _, _, _, _) in enumerate(admitted):
            if index != best_index:
                other_notes.append(
                    f"draft head: {label} left out; {cost:.2f} ms a token against "
                    f"{best_cost:.2f} ms for {best_label}"
                )
        return planned(
            best_drafted,
            win_note,
            best_head,
            extra_notes=other_notes,
            draft_is_expert_source=best_expert_source,
        )

    return planned(strategy, extra_notes=rejections)
