"""Derive one launch's native settings, thread pools and server arguments.

``derive`` is a pure function of the machine characteristics, the model's
facts, the runtime facts and the platform. It chooses thread counts and
CPU placement, placement cost priors, and the host memory budget and margin; a
launch with a strategy prefills each prompt in one pass, or in the passes the
engine splits it into.
The pass shape changes the computation, for speed; everything else keeps it
bit-exact. Every prompt pass takes the engine's own route, the SSD sink, and the
VRAM budget's behaviour stays as the engine has it.

Which settings apply on a platform comes from the settings registry's scopes, so
every platform runs this one derivation.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

from inferssd.configuration.settings import (
    PLATFORMS,
    Setting,
    Snapshot,
    applies,
    parse,
    render,
    schema,
    uncomment,
)
from inferssd.launch.types import GPU_LAYERS, Threads
from inferssd.machine.characteristics import GPU, Characteristics, ComputeRow, dumps
from inferssd.machine.identity import TIER_BACKENDS
from inferssd.strategy.inputs import Experts, GPUState, ModelFacts, RuntimeFacts, cuda_device_order

# The engine's GB/s cost terms are 1e9 bytes per second: it prices a copy or a
# read at 1e3 / gbps microseconds per 1e6 bytes.
GB = 1e9
COST_MAX = 1e6  # the registry's bound on every place.costs term
MAX_THREADS = 256  # the launcher's bound on a thread pool
MAX_CPU = 511  # the highest CPU a server CPU mask holds
# Role reads the engine keeps in flight: 8 ring experts of 3 roles each.
IN_FLIGHT = 24
# One context checkpoint: a conversation's next turn most often returns to the
# end of the previous prompt. The engine makes room for it from the RAM expert
# cache, and the server's default of 32 would hold far more memory.
SERVER_ARGS = ("--ctx-checkpoints", "1")
# The host margin on memory a GPU shares with the host: the smallest margin that
# held under stress with the automatic VRAM tier growing into host memory.
UNIFIED_HEADROOM_MIB = 4096
# VRAM left free when other processes already use the GPU at launch, for them to
# grow into. A GPU this launch has to itself keeps nothing back: that memory would
# only cost expert slots.
SHARED_GPU_RESERVE_MIB = 1024


@dataclass(frozen=True)
class Choice:
    """A proposed setting: its literal as a settings file takes it, and why."""

    value_text: str
    reason: str


@dataclass(frozen=True)
class Inputs:
    characteristics_sha256: str
    model_paths: tuple[str, ...]
    platform: str


@dataclass(frozen=True)
class Strategy:
    settings: Mapping[str, Choice]
    threads: Threads
    server_args: tuple[str, ...]
    inputs: Inputs
    notes: tuple[str, ...]


def span(cpus: Sequence[int]) -> str:
    """CPU IDs as ascending ranges, such as 0-4,10; "none" for no CPU."""
    runs: list[list[int]] = []
    for cpu in sorted(cpus):
        if runs and runs[-1][1] + 1 == cpu:
            runs[-1][1] = cpu
        else:
            runs.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs) or "none"


def literal(item: Setting, platform: str) -> str:
    """ITEM's value as render() writes it, without key or receipt."""
    body, _ = uncomment(render(Snapshot((item,), platform)).split("\n")[1])
    return body.partition("=")[2].strip(" \t\r\n")


def offered(key: str, platform: str) -> bool:
    """Whether the engine has the setting KEY on PLATFORM, by the registry's scope."""
    return applies(schema()["properties"][key], platform)


def engine_gpu_backends(
    known: Optional[Sequence[str]], characteristics: Optional[Characteristics]
) -> frozenset[str]:
    """The launch engine's GPU backends: KNOWN, else those of the machine's GPUs, else none."""
    if known is not None:
        return frozenset(known)
    if characteristics is None:
        return frozenset()
    return frozenset(gpu["backend"] for gpu in characteristics["identity"]["hard"]["gpus"])


def tier_backends(
    known: Optional[Sequence[str]], characteristics: Optional[Characteristics]
) -> list[str]:
    """The launch engine's backends that carry the expert VRAM tier (identity.TIER_BACKENDS)."""
    backends = engine_gpu_backends(known, characteristics)
    return [backend for backend in TIER_BACKENDS if backend in backends]


def tier_gpus(
    runtime: RuntimeFacts, characteristics: Optional[Characteristics]
) -> Optional[tuple[GPUState, ...]]:
    """The GPUs the launch engine's VRAM tier can use now, None when they cannot be read."""
    if runtime.gpus is None:
        return None
    backends = tier_backends(runtime.gpu_backends, characteristics)
    return tuple(gpu for gpu in runtime.gpus if gpu.backend in backends)


def gpu_reserve_mib(usable: Optional[Sequence[GPUState]]) -> int:
    """The launch's VRAM reserve for other compute processes on usable devices."""
    return SHARED_GPU_RESERVE_MIB if any(gpu.processes for gpu in usable or ()) else 0


def _validated(choices: Mapping[str, tuple[str, str]], platform: str) -> dict[str, Choice]:
    """Each choice parsed by the configuration layer and written back in its canonical form."""
    for _, reason in choices.values():
        if "\n" in reason or "\r" in reason:
            raise ValueError("a strategy reason must be one line")
    checked = parse(
        None,
        "strategy",
        overrides=[(key, value) for key, (value, _) in choices.items()],
        platform=platform,
    )
    return {
        key: Choice(literal(checked.at(key), platform), why) for key, (_, why) in choices.items()
    }


def _performance(characteristics: Characteristics) -> set[int]:
    """The fastest cluster's CPUs; every CPU on a uniform machine."""
    clusters = characteristics["cpu"]["clusters"]
    fast = [row for row in clusters if row["kind"] == "performance"]
    return set((fast or clusters)[0]["cpus"]) if clusters else set()


def _unpinned(characteristics: Characteristics) -> list[ComputeRow]:
    """The compute rows measured with threads the scheduler places."""
    return [row for row in characteristics["compute"]["cpu"] if not row.get("cpus")]


def decode_threads(rows: Sequence[ComputeRow], name: str, most: int) -> Optional[tuple[int, str]]:
    """The fewest threads, up to MOST, at the best one-token NAME rate of ROWS, and why.

    Decode streams its CPU experts' weights from memory, which saturates before
    the CPUs run out. Past that a thread adds no rate, and at every layer the
    sink's call closes only once each thread of the pool joined it and ggml's
    barrier after the node waits for each one. A count reaches the best rate
    when its fastest quarter of calls streams at least as fast as the highest
    slowest-quarter rate across the measured counts. A best rate at the most threads
    measured, short of MOST, may still rise: decode then takes MOST. None when nothing
    was measured.
    """
    rates: dict[int, tuple[float, float, float]] = {}
    for row in rows:
        if row["format"].upper() != name or row["threads"] > most:
            continue
        for p in row["points"]:
            if p["tokens"] == 1 and p.get("weight_Bps", 0) > 0:
                rate, us = p["weight_Bps"], p["us"]
                rates[row["threads"]] = (
                    rate,
                    rate * us / p.get("us_q3", us),
                    rate * us / p.get("us_q1", us),
                )
    if not rates:
        return None
    best = max(rates, key=lambda count: (rates[count][0], -count))
    if best == max(rates) < most:
        return most, (
            f"{name} streams fastest at one token on the most threads measured, "
            f"{best} ({rates[best][0] / GB:.1f} GB/s), fewer than {most}"
        )
    # Floor by the highest slowest-quarter rate across all measured counts so a noisy high-thread
    # cliff (slightly higher median, collapsed q3) cannot drag selection down to a much slower low
    # thread count when a stable intermediate count clears a much higher slowest-quarter floor.
    ref = max(rates, key=lambda count: (rates[count][1], rates[count][0], -count))
    count = min(
        (c for c, (_, _, fast) in rates.items() if fast >= rates[ref][1]),
        default=ref,
    )
    if count == best:
        rate = rates[best][0] / GB
        return count, f"{name} streams fastest at one token on {best} threads ({rate:.1f} GB/s)"
    if count == ref:
        return count, (
            f"{name} streams fastest stably at one token on {count} threads "
            f"({rates[count][0] / GB:.1f} GB/s, slowest quarter {rates[count][1] / GB:.1f} GB/s "
            f"against {best}'s {rates[best][1] / GB:.1f} GB/s)"
        )
    return count, (
        f"the fewest threads that stream {name} at one token as fast as the best: {count} "
        f"({rates[count][0] / GB:.1f} GB/s) against {best} ({rates[best][0] / GB:.1f} GB/s)"
    )


def prefill_threads(rows: Sequence[ComputeRow], name: str, most: int) -> Optional[tuple[int, str]]:
    """The measured thread count, up to MOST, that computes NAME fastest at the longest prompt
    measured, and why; between equal rates, fewer threads. None when nothing was measured.

    A prompt pass computes its CPU experts. Past some count a thread adds little and every one
    more waits at each barrier for the slowest: on CPUs with slower cores, or where the CPUs are
    shared with other work, the fastest count is short of every CPU. The CPU probe measures
    every CPU but one too (probe_threads), so MOST is itself measured. A profile without it
    whose fastest count up to MOST is the most threads it measured there, with a count above
    MOST faster still, computes faster still on more threads: prefill then takes MOST, as
    decode_threads takes MOST where its rate may still rise.
    """
    own = [row for row in rows if row["format"].upper() == name]
    tokens = max(
        (p["tokens"] for row in own for p in row["points"] if p["tokens"] > 1 and p.get("flops")),
        default=0,
    )
    rates = {
        row["threads"]: point["flops"]
        for row in own
        for point in row["points"]
        if point["tokens"] == tokens and point.get("flops", 0) > 0
    }
    within = {count: flops for count, flops in rates.items() if count <= most}
    if not within:
        return None
    count = max(within, key=lambda n: (within[n], -n))
    faster = [n for n, flops in rates.items() if n > most and flops > within[count]]
    if count == max(within) < most and faster:
        return most, (
            f"{name} computes fastest at {tokens} tokens on the most threads measured up to "
            f"{most}, {count} ({within[count] / 1e9:.0f} GFLOP/s), and faster on {max(faster)} "
            f"({rates[max(faster)] / 1e9:.0f} GFLOP/s), so up to {most}"
        )
    return count, (
        f"the measured count with the most {name} FLOP/s at {tokens} tokens "
        f"({within[count] / 1e9:.0f} GFLOP/s), of up to {most}"
    )


def pinned_rate(
    characteristics: Characteristics, name: str, cpus: Sequence[int]
) -> Optional[float]:
    """NAME's weight bytes/s at one token, one thread pinned to each of CPUS."""
    want = sorted(cpus)
    for row in characteristics["compute"]["cpu"]:
        if row["format"].upper() == name and sorted(row.get("cpus", ())) == want:
            for point in row["points"]:
                if point["tokens"] == 1 and point.get("weight_Bps", 0) > 0:
                    return point["weight_Bps"]
    return None


def io_cpu(allowed: Sequence[int], strict: Sequence[int], performance: set[int]) -> tuple[int, ...]:
    """The CPU the sink's I/O threads keep: the one CPU the batch pool leaves them.

    The I/O thread submits the expert reads and takes their completions. Unpinned beside a
    batch pool on every other CPU, it moves between CPUs, and its drive queue and completion
    interrupts move with it, onto CPUs that sleep between them: on a DGX Spark a cold
    523-token DeepSeek-V4.1 prefill read 11.3 against 12.0 GB/s at the same queue depth, and
    took 17.8 against 16.8 s, until the thread kept one CPU. That CPU is outside the strict
    compute CPUs and, on a machine with a faster cluster, outside it: the highest such CPU.
    None when fewer than two CPUs are allowed.
    """
    free = [cpu for cpu in allowed if cpu not in set(strict)]
    if len(allowed) < 2 or not free:
        return ()
    other = [cpu for cpu in free if cpu not in performance]
    return ((other or free)[-1],)


def cpu_affinity(characteristics: Characteristics, runtime: RuntimeFacts) -> tuple[set[int], bool]:
    """The process's usable CPU IDs and whether the profile supports explicit pinning."""
    available = set(runtime.cpus)
    # Old Windows profiles stored placeholder IDs 0..N-1 and advertised pinning
    # when topology discovery refused multiple groups. Only the live IDs apply.
    old_group_error = (
        "topology unavailable: more than one processor group "
        "(over 64 logical CPUs) is not supported"
    )
    if (
        characteristics["identity"]["hard"]["platform"] == "windows"
        and characteristics["sections"]["cpu"]["detail"].partition(";")[0] == old_group_error
    ):
        return available, False
    available.intersection_update(row["id"] for row in characteristics["cpu"]["logical"])
    return available, characteristics["cpu"]["affinity_supported"]


def placement(
    characteristics: Characteristics, model: ModelFacts, runtime: RuntimeFacts, notes: list[str]
) -> tuple[Threads, tuple[int, ...], str]:
    """The thread pools, the I/O CPUs and the reason for both, by one rule on every platform.

    The CPU computes the type of the model's cpu_format: its routed experts' dominant type, or a
    model without routed experts' layers'. A prompt pass computes: it runs unpinned on the
    measured count that computes that type fastest (prefill_threads), at most every allowed CPU,
    but one where the sink's I/O threads read routed experts and threads can be pinned: those
    keep it (io_cpu). Decode streams the CPU's weights once a token, so it runs where one token
    streams them fastest: on the fewest unpinned threads at the best measured rate
    (decode_threads), or, where threads can be pinned and the profile measured it faster than
    those threads, on the performance cluster alone, one thread a CPU, its first CPUs as the
    pinned measurement placed them. The engine runs decode on fewer of them while the machine's
    other work needs their CPUs.
    """
    available, can_pin = cpu_affinity(characteristics, runtime)
    allowed = sorted(available)
    if not allowed:
        raise ValueError("none of the CPUs this process may use is in the machine characteristics")
    name = model.cpu_format.upper()
    unpinned = _unpinned(characteristics)
    # The sink's I/O threads read the routed experts; a model without them reads nothing so.
    reads = model.experts is not None
    most = min(MAX_THREADS, max(1, len(allowed) - 1) if reads else len(allowed))
    spare = (
        "every allowed CPU but one, which stays with the I/O threads"
        if reads
        else ("every allowed CPU")
    )
    batch, batch_why = prefill_threads(unpinned, name, most) or (
        most,
        f"{spare} ({name} not measured at a prompt)",
    )
    decode, decode_why = decode_threads(unpinned, name, min(MAX_THREADS, len(allowed))) or (
        most,
        f"{name} not measured at one token",
    )
    notes.append(f"threads: decode {decode}, {decode_why}")
    notes.append(f"threads: prefill {batch}, {batch_why}")
    if not can_pin:
        return (
            Threads(decode, batch, ()),
            (),
            "no I/O CPU: threads cannot be pinned on this platform",
        )
    performance = _performance(characteristics)
    fast = [cpu for cpu in allowed if cpu in performance]
    slow = [cpu for cpu in allowed if cpu not in performance]
    shape = f"{len(fast)} performance and {len(slow)} other" if fast and slow else "uniform"
    why = "one CPU cluster"
    if fast and slow:
        on_fast = pinned_rate(characteristics, name, fast) if fast == sorted(performance) else None
        on_pool = next(
            (
                one
                for row in unpinned
                if row["format"].upper() == name and row["threads"] == decode
                for one, _ in [_rates(row)]
                if one
            ),
            None,
        )
        if on_fast is None:
            why = f"no one-token {name} measurement of the performance cluster pinned"
        elif on_pool is None:
            why = f"no one-token {name} measurement of {decode} unpinned threads"
        elif on_fast <= on_pool:
            why = (
                f"{decode} unpinned threads stream {name} at one token as fast or faster "
                f"({on_pool / GB:.1f} against {on_fast / GB:.1f} GB/s pinned)"
            )
        elif fast[-1] > MAX_CPU:
            why = f"the performance CPUs up to CPU {fast[-1]} exceed a CPU mask"
        else:
            # Pinned rows on the cluster's first CPUs, the whole cluster's among them.
            prefixes = [
                row
                for row in characteristics["compute"]["cpu"]
                if row.get("cpus") == fast[: row["threads"]]
            ]
            pinned, chosen = decode_threads(prefixes, name, len(fast)) or (len(fast), "")
            io = io_cpu(allowed, fast[:pinned], performance) if reads else ()
            reason = (
                f"decode on the performance cluster {span(fast)}: pinned, one token streams "
                f"{name} at {on_fast / GB:.1f} GB/s there against {on_pool / GB:.1f} GB/s on "
                f"{decode} unpinned threads; prefill on {batch} unpinned threads; "
                + _io_reason(io, reads)
            )
            notes.append("threads: " + reason)
            if chosen:
                notes.append(f"threads: decode {pinned} of them, {chosen}")
            return Threads(pinned, batch, (), tuple(fast[:pinned])), io, reason
    io = io_cpu(allowed, (), performance) if reads else ()
    notes.append(
        f"threads: all placement, decode {decode} and prefill {batch} unpinned threads for the "
        f"{len(allowed)} allowed CPUs {span(allowed)} ({shape}); decode not on a cluster alone: "
        f"{why}"
    )
    return (
        Threads(decode, batch, ()),
        io,
        f"all placement: {_io_reason(io, reads)}, decode {decode} and prefill {batch} unpinned "
        f"threads for the {len(allowed)} allowed CPUs {span(allowed)}; decode not on a "
        f"cluster alone: {why}",
    )


def _io_reason(io: Sequence[int], reads: bool = True) -> str:
    if not reads:
        return "no I/O CPU: the model has no routed experts to read"
    return f"I/O on CPU {span(io)}" if io else "no I/O CPU: no CPU to spare"


def launch_conflicts(
    threads: Threads, io: Sequence[int], participants: int, platform: str
) -> list[str]:
    """What the launcher would refuse in these thread pools and CPU settings."""
    found = []
    counts = [count for count in (threads.decode, threads.batch) if count is not None]
    if any(type(count) is not int or not 1 <= count <= MAX_THREADS for count in counts):
        found.append(f"thread counts must be integers in 1..{MAX_THREADS}")
    cpus, decode_cpus = threads.cpus, threads.decode_cpus
    for ids in (cpus, decode_cpus):
        if len(set(ids)) != len(ids) or any(not 0 <= cpu <= MAX_CPU for cpu in ids):
            found.append(f"strict CPUs must be unique CPU IDs in 0..{MAX_CPU}")
    if cpus and decode_cpus:
        found.append("a decode CPU set excludes a CPU set for both thread pools")
    if (cpus or decode_cpus) and platform == "darwin":
        found.append("macOS cannot pin threads to CPUs")
    if cpus and any(count > len(cpus) for count in counts):
        found.append("thread counts exceed the strict CPUs")
    if decode_cpus and (threads.decode or 0) > len(decode_cpus):
        found.append("the decode thread count exceeds the decode CPUs")
    if set(io) & set(cpus + decode_cpus):
        found.append("cpu.io_cpus overlaps the strict compute CPUs")
    decode = threads.decode or (len(cpus) if cpus else None)
    if decode is not None and participants > decode:
        found.append("cpu.decode_participants exceeds the decode thread count")
    return found


def size(nbytes: float) -> str:
    """A byte count for a receipt: whole MiB where it is one."""
    if nbytes >= 1 << 20 and nbytes % (1 << 20) == 0:
        return f"{int(nbytes) >> 20} MiB"
    return f"{nbytes:.0f} bytes"


# Per role: weight bytes/s at one token, and FLOP/s by token count.
Rates = list[tuple[float, dict[int, float]]]


def _rates(row: ComputeRow) -> tuple[Optional[float], dict[int, float]]:
    """A row's weight bytes/s at one token and its FLOP/s by token count, positive values only."""
    one = next(
        (p["weight_Bps"] for p in row["points"] if p["tokens"] == 1 and p.get("weight_Bps", 0) > 0),
        None,
    )
    many = {p["tokens"]: p.get("flops", 0) for p in row["points"] if p["tokens"] > 1}
    return one, {tokens: flops for tokens, flops in many.items() if flops > 0}


def cpu_line(
    characteristics: Characteristics, experts: Experts, threads: int
) -> tuple[Optional[tuple[float, float]], str]:
    """The CPU's cost line of one expert in a grouped prefill pass, and how it was built.

    The engine prices an expert routed to ``r`` tokens of a pass at
    ``cpu_fixed_us + cpu_route_us * r`` microseconds of wall time: its gate,
    up and down products over those r tokens on the pass's THREADS (the batch
    pool); before decode has measured its own experts, the line at one route
    also prices a decode expert. At one token each role streams its weights,
    its slice bytes over the measured weight bytes/s; at n tokens it computes
    2 * rows * cols * n FLOP at the measured FLOP/s, n the largest token count
    measured. The line runs through both points and keeps both terms
    nonnegative as the engine's own fit does. Rates are interpolated linearly
    between the measured thread counts around THREADS, or taken from the
    nearest one outside them.
    """
    names = [role.format.upper() for role in experts.roles]
    rows = {(row["format"].upper(), row["threads"]): row for row in _unpinned(characteristics)}
    missing = sorted(set(names) - {name for name, _ in rows})
    if missing:
        return None, "no CPU compute measurement of " + ", ".join(missing)
    measured: dict[int, Rates] = {}
    for count in sorted({count for _, count in rows}):
        roles = [_rates(rows[name, count]) for name in names if (name, count) in rows]
        if len(roles) == len(names) and all(one is not None for one, _ in roles):
            measured[count] = [(one or 0.0, many) for one, many in roles]

    def shared(counts: Sequence[int]) -> set[int]:
        """Token counts above one measured for every role at every count of COUNTS."""
        return set.intersection(*(set(many) for count in counts for _, many in measured[count]))

    measured = {count: rates for count, rates in measured.items() if shared([count])}
    if not measured:
        return None, "no thread count measured every expert format at one and more tokens"
    lower = max((count for count in measured if count <= threads), default=None)
    upper = min((count for count in measured if count >= threads), default=None)
    pair = sorted({count for count in (lower, upper) if count is not None})
    if not shared(pair):
        pair = [min(pair, key=lambda count: (abs(count - threads), count))]
    tokens = max(shared(pair))
    share = (threads - pair[0]) / (pair[1] - pair[0]) if len(pair) == 2 else 0.0

    def rate(role: int, at: int) -> float:
        values = [
            measured[count][role][0] if at == 1 else measured[count][role][1][at] for count in pair
        ]
        return values[0] + share * (values[-1] - values[0])

    one_us = sum(role.slice_bytes() / rate(i, 1) for i, role in enumerate(experts.roles)) * 1e6
    many_us = 1e6 * sum(
        2.0 * role.rows * role.cols * tokens / rate(i, tokens)
        for i, role in enumerate(experts.roles)
    )
    route = (many_us - one_us) / (tokens - 1)
    fixed = one_us - route
    if fixed < 0:
        fixed, route = 0.0, (one_us + tokens * many_us) / (1 + tokens * tokens)
    elif route < 0:
        fixed, route = (one_us + many_us) / 2, 0.0
    source = (
        f"the {pair[0]}-thread measurement"
        if len(pair) == 1
        else f"the {pair[0]}- and {pair[1]}-thread measurements"
    )
    why = (
        f"one {'/'.join(names)} expert, latent {experts.up.cols} hidden {experts.up.rows}, "
        f"on {threads} threads ({source}): {one_us:.1f} us at 1 token, "
        f"{many_us:.1f} us at {tokens} tokens"
    )
    if max(fixed, route) > COST_MAX:
        return None, why + ", beyond the cost term range"
    return (fixed, route), why


def drive_rate(
    characteristics: Characteristics, experts: Experts, key: Optional[str]
) -> tuple[Optional[float], str]:
    """The model drive's read rate in GB/s for the requests the engine issues.

    The engine reads each active role of an expert as its own request. Take
    the measured size nearest the mean role read on a log scale.
    The engine keeps up to IN_FLIGHT of those reads
    queued, so the rate is the best median between the size's knee and that
    depth (or the reader's own cap). When the knee is deeper than the cap,
    use the best measured rate at a depth the reader can reach.
    """
    if key is None:
        return None, "the drive holding the model is not known"
    entry = next((row for row in characteristics["storage"] if row["drive_key"] == key), None)
    if entry is None:
        return None, f"no measurement of the drive {key}; run inferssd profile --model <model>"
    name = key if entry["model"] == "unknown" else entry["model"]
    request = experts.mean_role_read_bytes
    knee = min(entry["knee"], key=lambda row: (abs(math.log(row["bytes"] / request)), row["bytes"]))
    deepest = min(IN_FLIGHT, entry["qd_cap"] or IN_FLIGHT)
    shallowest = knee["qd"] if knee["qd"] <= deepest else 1
    points = [
        row
        for row in entry["random_read"]
        if row["bytes"] == knee["bytes"] and shallowest <= row["qd"] <= deepest and row["Bps"] > 0
    ]
    if not points:
        return None, f"no read rate of {size(knee['bytes'])} reads on {name} up to QD {deepest}"
    # The fastest median wins; between equal rates, the shallower queue.
    best = max(points, key=lambda row: (row["Bps"], -row["qd"]))
    rate = best["Bps"] / GB
    if rate > COST_MAX:
        return None, f"a read rate of {rate} GB/s is beyond the cost term range"
    selection = (
        f"the best from its knee QD {knee['qd']} up to QD {deepest}"
        if knee["qd"] <= deepest
        else f"the best measured up to QD {deepest}, capped below its knee QD {knee['qd']}"
    )
    return rate, (
        f"the drive {name} reads {rate:.2f} GB/s with {size(knee['bytes'])} reads at QD "
        f"{best['qd']}, {selection} "
        f"(a role read is {size(request)} on average)"
    )


def link_rates(
    characteristics: Characteristics, runtime: RuntimeFacts
) -> tuple[dict[str, float], str]:
    """Pinned and pageable host-to-device rates in GB/s at the largest measured copy."""
    tier = tier_backends(runtime.gpu_backends, characteristics)
    if not tier:
        backends = engine_gpu_backends(runtime.gpu_backends, characteristics)
        hard_gpus = characteristics["identity"]["hard"]["gpus"]
        lane_gpus = [gpu for gpu in hard_gpus if gpu["backend"] in backends]
        if len(hard_gpus) == 1 and len(lane_gpus) == 1:
            lane_gpu = lane_gpus[0]
            if lane_gpu.get("vram_bytes", 0) == 0 or characteristics["memory"].get("unified"):
                return {}, f"{lane_gpu['name']} shares host memory: no copy over a link"
            return (
                {},
                f"{lane_gpu['name']} runs on {lane_gpu['backend']}: "
                "link rates are calibrated at runtime",
            )
        if (
            not hard_gpus
            and characteristics["memory"].get("unified")
            and (
                "Metal" in backends
                or (
                    runtime.gpu_backends is None
                    and characteristics["identity"]["hard"]["platform"] == "darwin"
                )
            )
        ):
            return {}, "the GPU shares host memory: no copy over a link"
        if backends:
            names = "/".join(sorted(backends))
            return {}, f"{names} link rates are calibrated at runtime"
    present = tier_gpus(runtime, characteristics)
    names = "/".join(tier) or "tier"
    if present is None:
        return {}, f"the {names} GPUs could not be read now"
    if len(present) != 1:
        if not present:
            return {}, f"no {names} GPU is usable now"
        return {}, f"{len(present)} {names} GPUs are usable; link rates are per device"
    gpu = next((row for row in characteristics["gpus"] if row["uuid"] == present[0].uuid), None)
    if gpu is None:
        return {}, f"the GPU {present[0].uuid} was not measured"
    if gpu["integrated"]:
        return {}, f"{gpu['name']} shares host memory: no copy over a link"
    terms, parts = {}, []
    copies = (
        ("link_gbps", "pinned", gpu["h2d"]["pinned"]),
        ("pageable_gbps", "pageable", gpu["h2d"]["pageable"]),
    )
    for term, kind, rows in copies:
        if not rows:
            continue
        largest = max(rows, key=lambda row: row["bytes"])
        rate = largest["Bps"] / GB
        if 0 < rate <= COST_MAX:
            terms[term] = rate
            parts.append(f"{kind} {rate:.2f} GB/s at {size(largest['bytes'])}")
    return terms, f"{gpu['name']} host-to-device " + (", ".join(parts) or "not measured")


def dram_rate(characteristics: Characteristics, threads: int) -> tuple[Optional[float], str]:
    """Measured host DRAM read rate in GB/s at THREADS.

    Linearly interpolates positive ``memory.dram_read_Bps`` measurements between
    the bracketing thread counts around THREADS, clamping to the nearest
    measured thread count outside them.
    """
    measured: dict[int, float] = {}
    for row in characteristics["memory"]["dram_read_Bps"]:
        bps = row.get("Bps", 0)
        if bps > 0 and math.isfinite(bps):
            count = row["threads"]
            measured[count] = max(measured.get(count, 0.0), float(bps))
    if not measured:
        return None, "no host DRAM read measurement"
    lower = max((count for count in measured if count <= threads), default=None)
    upper = min((count for count in measured if count >= threads), default=None)
    pair = sorted({count for count in (lower, upper) if count is not None})
    share = (threads - pair[0]) / (pair[1] - pair[0]) if len(pair) == 2 else 0.0
    bps = measured[pair[0]] + share * (measured[pair[-1]] - measured[pair[0]])
    rate = bps / GB
    source = (
        f"the {pair[0]}-thread measurement"
        if len(pair) == 1
        else f"the {pair[0]}- and {pair[1]}-thread measurements"
    )
    why = f"host DRAM reads {rate:.2f} GB/s on {threads} threads ({source})"
    if not (0 < rate <= COST_MAX):
        return None, why + ", beyond the cost term range"
    return rate, why


def _costs(terms: Mapping[str, float], reasons: Sequence[str]) -> Optional[tuple[str, str]]:
    if not terms:
        return None
    value = ",".join(f"{term}={number:.17g}" for term, number in sorted(terms.items()))
    return value, "; ".join(reasons)


def single_gpu(characteristics: Characteristics, runtime: RuntimeFacts) -> Optional[GPU]:
    """The profiled GPU when it is the one GPU the launch engine's VRAM tier can use."""
    present = tier_gpus(runtime, characteristics)
    return next(
        (
            row
            for row in characteristics["gpus"]
            if present and len(present) == 1 and row["uuid"] == present[0].uuid
        ),
        None,
    )


def host_headroom_mib(
    characteristics: Characteristics, runtime: RuntimeFacts, platform: str
) -> Optional[int]:
    """The host margin a launch sets as host.headroom_mib, or None to keep the engine's own.

    On Linux with one usable GPU that shares host memory, UNIFIED_HEADROOM_MIB. macOS keeps the
    engine's: the engine measures room by the kernel's own live thresholds (its free target and
    its file cache minimum kept back).
    """
    if platform == "linux":
        device = single_gpu(characteristics, runtime)
        if device is not None and device["integrated"]:
            return UNIFIED_HEADROOM_MIB
    return None


def _cuda_layer_counts(layers: Sequence[int], room: Sequence[int], reserve: int) -> list[int]:
    layers = layers[-GPU_LAYERS:]
    if not layers or min(room) <= 0:
        return []
    # load_tensors assigns position i to the first cumulative free-memory
    # share above i / n. Pass the resulting integer counts to the loader so a
    # second memory reading cannot shift a checked boundary.
    free = [size + reserve for size in room]
    total = sum(free)
    counts = []
    start = 0
    cumulative = 0
    for size, available in zip(free, room):
        cumulative += size
        end = (len(layers) * cumulative + total - 1) // total
        if sum(layers[start:end]) > available:
            break
        counts.append(end - start)
        start = end
    else:
        return counts

    if sum(layers) <= max(room):
        return []  # the best card can hold all the dense weights

    # A model may need several cards for its dense weights alone. Taking
    # the longest prefix that fits leaves the least work for the next card.
    counts = []
    start = 0
    for available in room:
        end = start
        while end < len(layers) and layers[end] <= available:
            available -= layers[end]
            end += 1
        counts.append(end - start)
        start = end
    return counts if start == len(layers) else []


def cuda_placement(
    characteristics: Characteristics,
    model: ModelFacts,
    runtime: RuntimeFacts,
    reserve_mib: int,
    force_unified: bool,
    fit_layers: bool,
) -> tuple[str, ...]:
    devices = tier_gpus(runtime, characteristics)
    if model.experts is None or not devices or len(devices) < 2:
        return ()
    order = cuda_device_order(characteristics) if runtime.cuda_uuids is None else runtime.cuda_uuids
    readings = {device.uuid: device for device in devices}
    if len(order) != len(devices) or set(order) != readings.keys():
        return ()
    devices = tuple(readings[uuid] for uuid in order)
    measured = {gpu["uuid"]: gpu for gpu in characteristics["gpus"]}
    room = []
    unified = force_unified
    for device in devices:
        gpu = measured.get(device.uuid)
        if device.backend != "CUDA" or gpu is None or device.free_bytes is None:
            return ()
        unified = unified or gpu["integrated"]
        # The native context registers the same allocation floor on every attached device.
        room.append(device.free_bytes - (reserve_mib << 20))
    best = max(range(len(room)), key=room.__getitem__)
    # A resident model gains no cache capacity from crossing a device boundary.
    # Layer splitting requires discrete GPUs, each with room for its own buffers.
    if not unified and room[best] < model.dense_bytes + model.experts.routed_bytes:
        counts = _cuda_layer_counts(model.cuda_layer_bytes, room, reserve_mib << 20)
        if sum(count > 0 for count in counts) > 1:
            if fit_layers:
                # A fixed tensor split prevents the native fitter from adjusting the layers.
                return ("--split-mode", "layer")
            return ("--split-mode", "layer", "--tensor-split", ",".join(map(str, counts)))
    return ("--split-mode", "none", "--main-gpu", str(best))


def derive(
    characteristics: Characteristics,
    model: ModelFacts,
    runtime: RuntimeFacts,
    platform: str,
    *,
    model_drive_key: Optional[str],
    vram_reserve_mib: Optional[int] = None,
    force_unified: bool = False,
    fit_layers: bool = False,
) -> Strategy:
    """The strategy for one launch of MODEL on this machine; see the module docstring."""
    if platform not in PLATFORMS:
        raise ValueError("unknown platform " + platform)
    text = dumps(characteristics)
    if characteristics["identity"]["hard"]["platform"] != platform:
        raise ValueError("the machine characteristics describe another platform")
    notes: list[str] = []
    choices: dict[str, tuple[str, str]] = {}
    threads, io, why = placement(characteristics, model, runtime, notes)
    choices["cpu.io_cpus"] = (span(io) if io else "", why)
    choices["cpu.decode_participants"] = ("0", "decode computes on every thread of its pool")
    conflicts = launch_conflicts(threads, io, 0, platform)
    if conflicts or threads.batch is None:
        raise AssertionError("derived thread pools the launcher refuses: " + "; ".join(conflicts))

    # The cost priors price where each routed expert computes; a model without them has none.
    experts = model.experts
    if experts is None:
        notes.append("place.costs: omitted, the model has no routed experts to place")
    else:
        terms: dict[str, float] = {}
        reasons: list[str] = []
        line, why = cpu_line(characteristics, experts, threads.batch)
        if line is not None:
            terms["cpu_fixed_us"], terms["cpu_route_us"] = line
            reasons.append(f"cpu {line[0]:.1f} + {line[1]:.2f} us a route for {why}")
        notes.append(
            "place.costs: cpu "
            + (f"{line[0]:.1f} + {line[1]:.2f} us a route for " if line else "omitted, ")
            + why
        )
        link, why = link_rates(characteristics, runtime)
        terms.update(link)
        if link:
            reasons.append(why)
        notes.append("place.costs: link " + ("" if link else "omitted, ") + why)
        drive, why = drive_rate(characteristics, experts, model_drive_key)
        if drive is not None:
            terms["drive_gbps"] = drive
            reasons.append(why)
        notes.append("place.costs: drive " + ("" if drive is not None else "omitted, ") + why)
        dram, why = dram_rate(characteristics, threads.decode or threads.batch)
        if dram is not None:
            terms["dram_gbps"] = dram
            reasons.append(why)
        notes.append("place.costs: dram " + ("" if dram is not None else "omitted, ") + why)
        costs = _costs(terms, reasons)
        if costs is not None:
            choices["place.costs"] = costs

    # The VRAM tier's budget, where the engine has the tier (CUDA, ROCm). A GPU lane (Vulkan,
    # Metal) takes the default.
    tier = tier_backends(runtime.gpu_backends, characteristics)
    if tier:
        listed = {
            gpu["uuid"]
            for gpu in characteristics["identity"]["hard"]["gpus"]
            if gpu["backend"] in tier
        }
        usable = tier_gpus(runtime, characteristics)
        names = "/".join(tier)
        if usable is None:
            notes.append(f"vram.budget: default; the {names} GPUs could not be read now")
        elif not usable:
            extra = f", although the machine has {len(listed)}" if listed else ""
            choices["vram.budget"] = ("0", f"no {names} GPU is usable now" + extra)
            notes.append(f"vram.budget: 0, no {names} GPU is usable now" + extra)
        else:
            known = [gpu for gpu in usable if gpu.uuid in listed]
            if known:
                notes.append("vram.budget: default auto for " + ", ".join(g.uuid for g in known))
            else:
                notes.append(
                    "vram.budget: default auto; the usable GPU is not in the characteristics, "
                    "run inferssd profile again"
                )
            reserve = gpu_reserve_mib(usable)
            if reserve:
                busy = [
                    f"{gpu.uuid} runs {gpu.processes} compute process(es)"
                    for gpu in usable
                    if gpu.processes
                ]
                why = ", ".join(busy) + f"; {reserve} MiB stays free for them"
                choices["vram.reserve_mib"] = (str(reserve), why)
                notes.append("vram.reserve_mib: " + why)
                if vram_reserve_mib is None:
                    vram_reserve_mib = reserve
        device = single_gpu(characteristics, runtime)
        if host_headroom_mib(characteristics, runtime, platform) == UNIFIED_HEADROOM_MIB:
            assert device is not None
            choices["host.headroom_mib"] = (
                str(UNIFIED_HEADROOM_MIB),
                f"{device['name']} shares host memory: the smallest host margin that held under "
                "stress with the automatic VRAM tier",
            )
            notes.append(f"host.headroom_mib: {UNIFIED_HEADROOM_MIB}, the GPU shares host memory")
        # Every pass takes the SSD sink. It reads each expert a pass routes to once, from the VRAM
        # tier, the RAM cache or the drive, places it on the CPU or the GPU by place.costs, and
        # seeds the VRAM tier for decode.
        if experts is not None:
            notes.append(
                "prefill: the SSD sink for every pass; it reads only what the VRAM tier and the "
                "RAM cache do not hold"
            )
    # A prompt in one pass, on every platform: a pass reads every expert it routes to once, whatever
    # computes it. The engine reserves each prompt's own graph, and the expert caches give back what
    # it needs; it splits a prompt whose graph does not fit or, on a Mac, would take too much of the
    # experts' RAM cache. A model without routed experts reads none of its weights a pass, and keeps
    # the launch's batch sizes.
    if experts is not None:
        notes.append(
            "prefill: one pass a prompt, -b and -ub as large as the context, unless the engine "
            "splits it; a pass reads every expert it routes to once"
        )
    else:
        notes.append(
            "prefill: the launch's batch sizes; a pass reads none of the model's weights, which "
            "has no routed experts"
        )
    if offered("host.budget_mib", platform) and runtime.memory_budget_bytes:
        mib = runtime.memory_budget_bytes >> 20
        if mib:
            choices["host.budget_mib"] = (
                str(mib),
                f"the memory budget of {runtime.memory_budget_bytes} bytes",
            )
            notes.append(f"host.budget_mib: {mib} from the memory budget")
    arguments = SERVER_ARGS + cuda_placement(
        characteristics, model, runtime, vram_reserve_mib or 0, force_unified, fit_layers
    )
    notes.append("server: " + " ".join(arguments))
    return Strategy(
        settings=_validated(choices, platform),
        threads=threads,
        server_args=arguments,
        inputs=Inputs(hashlib.sha256(text.encode()).hexdigest(), model.paths, platform),
        notes=tuple(notes),
    )
