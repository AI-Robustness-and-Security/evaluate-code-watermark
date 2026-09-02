# Copyright 2024-2025 evaluate-code-watermark.
#
# Sandboxed C++ execution for HumanEvalPack Pass@k.
#
# Replaces OctoPack's ``unsafe_execute_cpp``, which runs model-generated
# binaries with no resource limits and, on timeout, kills only its Python
# wrapper. The compiled binary is a grandchild process, so it survives as an
# orphan. Generated C++ routinely contains unsigned underflow in loop bounds
# (``for i < v.size() - 2`` on a short vector) and plain infinite loops, so
# those orphans accumulate and can exhaust host memory and CPU.
#
# Every program here runs in its own process group under explicit rlimits, and
# the whole group is killed on timeout. Paths are absolute so nothing chdirs
# the shared interpreter, which OctoPack's ``create_tempdir`` does even though
# it is called from a thread pool.

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from evaluation.tools.pass_at_k import pass_at_k

# HumanEval-X task 162 hashes with OpenSSL, so upstream always links it.
CPP_LINK_FLAGS = ("-lcrypto", "-lssl")
CPP_STANDARD = "-std=c++11"

_MISSING_SSL_MARKERS = ("cannot find -lssl", "cannot find -lcrypto")


class MissingCppToolchain(RuntimeError):
    """Raised when g++ or the OpenSSL dev libraries are unavailable."""


@dataclass(frozen=True)
class CppSandboxConfig:
    """Resource ceilings applied to each compiled program.

    Defaults are far above what a correct HumanEvalPack solution needs; they
    exist only to bound runaway generations.
    """

    address_space_bytes: int = 2 * 1024**3
    cpu_seconds: int = 10
    wall_seconds: float = 15.0
    compile_seconds: float = 60.0
    output_bytes: int = 1 * 1024**2

    @classmethod
    def from_env(cls) -> "CppSandboxConfig":
        def _num(name: str, default, cast):
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                return default
            return cast(raw)

        return cls(
            address_space_bytes=int(
                _num("HEP_CPP_MEMORY_GB", 2.0, float) * 1024**3
            ),
            cpu_seconds=_num("HEP_CPP_CPU_SECONDS", 10, int),
            wall_seconds=_num("HEP_CPP_WALL_SECONDS", 15.0, float),
            compile_seconds=_num("HEP_CPP_COMPILE_SECONDS", 60.0, float),
            output_bytes=_num("HEP_CPP_OUTPUT_BYTES", 1 * 1024**2, int),
        )


def _limit_prefix(config: CppSandboxConfig) -> List[str]:
    """prlimit argv prefix, or [] when prlimit is unavailable."""
    if shutil.which("prlimit") is None:
        return []
    return [
        "prlimit",
        f"--as={config.address_space_bytes}",
        f"--cpu={config.cpu_seconds}:{config.cpu_seconds + 1}",
        f"--fsize={config.output_bytes}",
        "--",
    ]


def _rlimit_preexec(config: CppSandboxConfig):
    """Fallback limiter for hosts without prlimit."""
    import resource

    def _apply() -> None:
        resource.setrlimit(
            resource.RLIMIT_AS,
            (config.address_space_bytes, config.address_space_bytes),
        )
        resource.setrlimit(
            resource.RLIMIT_CPU, (config.cpu_seconds, config.cpu_seconds + 1)
        )
        resource.setrlimit(
            resource.RLIMIT_FSIZE, (config.output_bytes, config.output_bytes)
        )

    return _apply


def _read_capped(path: Path, limit: int) -> str:
    try:
        with open(path, "rb") as handle:
            blob = handle.read(limit)
    except OSError:
        return ""
    return blob.decode("utf-8", errors="replace")


def _compile(source: Path, binary: Path, config: CppSandboxConfig):
    return subprocess.run(
        ["g++", CPP_STANDARD, str(source), *CPP_LINK_FLAGS, "-o", str(binary)],
        capture_output=True,
        timeout=config.compile_seconds,
    )


def _execute(binary: Path, workdir: Path, config: CppSandboxConfig) -> str:
    """Run one compiled binary; return an OctoPack-style status string."""
    stdout_path = workdir / "stdout.log"
    stderr_path = workdir / "stderr.log"
    prefix = _limit_prefix(config)
    popen_kwargs: Dict[str, Any] = {}
    if not prefix:
        popen_kwargs["preexec_fn"] = _rlimit_preexec(config)

    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        process = subprocess.Popen(
            [*prefix, str(binary)],
            cwd=str(workdir),
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            **popen_kwargs,
        )
        try:
            returncode = process.wait(timeout=config.wall_seconds)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            return "timed out"
        except BaseException:
            _kill_group(process)
            raise

    if returncode == 0:
        return "passed"
    # Negative codes are signals: -6 abort (failed assert), -9 CPU/kill,
    # -11 segfault from out-of-bounds indexing.
    detail = _read_capped(stderr_path, config.output_bytes) or _read_capped(
        stdout_path, config.output_bytes
    )
    if returncode < 0:
        name = signal.Signals(-returncode).name
        return f"failed: killed by {name}" + (f": {detail}" if detail else "")
    return f"failed: exit {returncode}" + (f": {detail}" if detail else "")


def _kill_group(process: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group so nothing is orphaned."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_cpp_program(check_program: str, config: CppSandboxConfig) -> str:
    """Compile and run one full C++ program. Returns an OctoPack status string."""
    with tempfile.TemporaryDirectory(prefix="hep_cpp_") as tmp:
        workdir = Path(tmp)
        source = workdir / "test.cpp"
        source.write_text(check_program, encoding="utf-8")
        binary = workdir / "a.out"

        try:
            compiled = _compile(source, binary, config)
        except subprocess.TimeoutExpired:
            return "failed: compilation timed out"
        except FileNotFoundError as exc:
            raise MissingCppToolchain(
                "g++ not found. Install build-essential (see README -> Install)."
            ) from exc

        if compiled.returncode != 0:
            stderr = (compiled.stderr or compiled.stdout or b"").decode(
                "utf-8", errors="replace"
            )
            if any(marker in stderr for marker in _MISSING_SSL_MARKERS):
                raise MissingCppToolchain(
                    "g++ cannot link -lcrypto/-lssl, so every HumanEvalPack C++ "
                    "program would be scored as failed and Pass@k would be 0. "
                    "Install libssl-dev (see README -> Install)."
                )
            return f"failed: compilation error: {stderr[: config.output_bytes]}"

        return _execute(binary, workdir, config)


def compute_cpp_pass_at_k(
    predictions: Sequence[Sequence[str]],
    references: Sequence[str],
    k: Iterable[int],
    num_workers: int = 4,
    config: CppSandboxConfig | None = None,
) -> Tuple[Dict[str, float], Dict[int, List[Tuple[int, Dict[str, Any]]]]]:
    """Sandboxed drop-in for ``code_eval_octopack`` with ``language="cpp"``.

    Returns ``(pass_at_k, results)`` in the same shape OctoPack produces.
    """
    config = config or CppSandboxConfig.from_env()
    ks = [int(x) for x in k]

    jobs: List[Tuple[int, int, str]] = []
    for task_id, (candidates, test_case) in enumerate(zip(predictions, references)):
        for completion_id, candidate in enumerate(candidates):
            jobs.append((task_id, completion_id, candidate + "\n" + test_case))

    results: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        statuses = pool.map(lambda job: run_cpp_program(job[2], config), jobs)
        for (task_id, completion_id, _), status in zip(jobs, statuses):
            results.setdefault(task_id, []).append(
                (
                    completion_id,
                    {
                        "task_id": task_id,
                        "completion_id": completion_id,
                        "passed": status == "passed",
                        "result": status,
                    },
                )
            )

    totals: List[int] = []
    corrects: List[int] = []
    for task_id in sorted(results):
        results[task_id].sort()
        passed = [entry["passed"] for _, entry in results[task_id]]
        totals.append(len(passed))
        corrects.append(sum(passed))

    pass_scores: Dict[str, float] = {}
    for value in ks:
        if not totals or any(total < value for total in totals):
            continue
        estimates = [pass_at_k(n, c, value) for n, c in zip(totals, corrects)]
        pass_scores[f"pass@{value}"] = float(sum(estimates) / len(estimates))
    return pass_scores, results
