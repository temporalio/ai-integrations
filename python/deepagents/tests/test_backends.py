"""``TemporalBackend`` routes real-I/O backend ops through activities.

A backend that touches disk or a shell must not run its operations from workflow
code. ``TemporalBackend`` wraps such a backend so each op becomes a
``deepagents.backend_op`` activity. The wrapped backend here is a plain object
(no LangChain / deepagents needed), so this boots a real server and proves the
op crosses the activity boundary.

A state-only backend needs no wrapping — that path is covered against the real
``deepagents.StateBackend`` when it is importable.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import gc
import inspect
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from temporalio.testing import ActivityEnvironment, WorkflowEnvironment

pytest.importorskip("deepagents")
pytest.importorskip("langchain_core")

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.deepagents import DeepAgentsPlugin, TemporalBackend
from temporalio.deepagents._activity import BackendOpInput, DeepAgentActivities
from temporalio.deepagents._tools import (
    lookup_backend,
    register_backend,
    registered_backends,
)
from temporalio.worker import Worker
from tests.helpers.deepagents import (
    all_scheduled_attributes,
    count_scheduled_activities,
    scheduled_attributes,
)

BACKEND_OP = "deepagents.backend_op"


class RecordingBackend:
    """A minimal backend doing 'real' work off-workflow, exposing both halves
    of the deepagents backend protocol: a sync op (``read``) and its async
    twin (``aread``). The async twin is the regression-critical case —
    deepagents' filesystem middleware calls ``aread``/``awrite``/…, and an
    earlier op list intercepted only sync names, so agent-driven file tools
    ran their I/O in-workflow."""

    def read(self, file_path: str) -> str:
        return f"contents of {file_path}"

    async def aread(self, file_path: str) -> str:
        return f"acontents of {file_path}"

    # ``delete`` is optional in the protocol (deepagents >= 0.7); a backend that
    # has it must still cross the activity boundary like every other op.
    async def adelete(self, file_path: str) -> str:
        return f"deleted {file_path}"

    def delete(self, file_path: str) -> str:
        return f"deleted {file_path}"


@workflow.defn
class BackendWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        backend = TemporalBackend(
            RecordingBackend(),
            activity_options={"start_to_close_timeout": timedelta(seconds=10)},
        )
        sync_out = await backend.read(path)
        async_out = await backend.aread(path)
        deleted = await backend.adelete(path)
        return f"{sync_out}|{async_out}|{deleted}"


# Resolve framework symbols through the imported module to avoid confusing
# the top-level package with this same-named test directory.
_deepagents_mod = pytest.importorskip("deepagents")
_backends_mod = pytest.importorskip("deepagents.backends")
_protocol_mod = pytest.importorskip("deepagents.backends.protocol")
create_deep_agent = _deepagents_mod.create_deep_agent
FilesystemBackend = _backends_mod.FilesystemBackend
LocalShellBackend = _backends_mod.LocalShellBackend
StateBackend = _backends_mod.StateBackend


# A state-only backend is pure workflow state and must NOT schedule an activity.
@workflow.defn
class StateBackendWorkflow:
    @workflow.run
    async def run(self) -> str:
        backend = StateBackend()
        # Merely holding a StateBackend schedules no activity; it is not
        # wrapped. Return the class provenance so the assertion is on a real
        # runtime property rather than a statically-decidable comparison.
        return type(backend).__module__


# The full agent-level seam: a REAL Deep Agent whose BUILT-IN file tools drive a
# REAL FilesystemBackend through TemporalBackend. This is the path a fake-backend
# test cannot cover: deepagents' filesystem middleware calls the ASYNC protocol
# (`awrite` / `aread`), and the ops return protocol dataclasses (WriteResult /
# ReadResult) that must survive the activity boundary as real objects — the
# middleware reads their attributes in-workflow.
@workflow.defn
class FilesystemAgentWorkflow:
    @workflow.run
    async def run(self, root_dir: str) -> str:
        backend = TemporalBackend(
            FilesystemBackend(root_dir=root_dir, virtual_mode=True),
            activity_options={"start_to_close_timeout": timedelta(seconds=10)},
        )
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5",
            backend=backend,
            system_prompt="Write the note, read it back, then report it.",
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Note 'hello' down."}]}
        )
        return str(result["messages"][-1].content)


@pytest.mark.asyncio
async def test_temporal_backend_op_activity(env: WorkflowEnvironment) -> None:
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-backend",
        workflows=[BackendWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            BackendWorkflow.run,
            "notes.txt",
            id=f"da-backend-{uuid.uuid4()}",
            task_queue="da-backend",
        )
        out = await handle.result()

    assert out == "contents of notes.txt|acontents of notes.txt|deleted notes.txt"
    counts = await count_scheduled_activities(handle)
    # One activity per op — the sync read, the async aread, and the optional
    # adelete all cross.
    assert counts[BACKEND_OP] == 3, counts
    # Backend operations are opt-in for heartbeats: no default timeout.
    attrs = await scheduled_attributes(handle, BACKEND_OP)
    assert attrs.heartbeat_timeout.ToTimedelta() == timedelta(0)
    assert attrs.start_to_close_timeout.ToTimedelta() == timedelta(seconds=10)


@workflow.defn
class BackendHeartbeatOptionsWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        overridden = TemporalBackend(
            RecordingBackend(),
            activity_options={"heartbeat_timeout": timedelta(seconds=7)},
        )
        opted_out = TemporalBackend(
            RecordingBackend(),
            activity_options={"heartbeat_timeout": None},
        )
        return f"{await overridden.read(path)}|{await opted_out.read(path)}"


class BlockingReadBackend:
    """A backend whose SYNC ``read`` blocks its thread — the shape of
    ``LocalShellBackend.execute`` (``subprocess.run``) — so heartbeats keep
    flowing during it only if ``backend_op`` dispatches it off the event
    loop (``backend_ops_in_thread``)."""

    def read(self, file_path: str) -> str:
        time.sleep(3)
        return f"slow contents of {file_path}"


@workflow.defn
class BlockingReadWorkflow:
    @workflow.run
    async def run(self, path: str) -> str:
        backend = TemporalBackend(
            BlockingReadBackend(),
            activity_options={
                "start_to_close_timeout": timedelta(seconds=30),
                "heartbeat_timeout": timedelta(seconds=2),
                "retry_policy": RetryPolicy(maximum_attempts=1),
            },
        )
        return await backend.read(path)


@pytest.mark.asyncio
async def test_backend_activity_heartbeat_options_win(
    env: WorkflowEnvironment,
) -> None:
    """``TemporalBackend(activity_options=...)`` heartbeat values are applied
    as configured (backends have no default), ``heartbeat_timeout=None``
    included."""
    async with Worker(
        env.client,
        task_queue="da-backend-hb-opts",
        workflows=[BackendHeartbeatOptionsWorkflow],
        plugins=[DeepAgentsPlugin()],
    ):
        handle = await env.client.start_workflow(
            BackendHeartbeatOptionsWorkflow.run,
            "notes.txt",
            id=f"da-backend-hb-opts-{uuid.uuid4()}",
            task_queue="da-backend-hb-opts",
        )
        assert "contents of notes.txt|contents of notes.txt" in await handle.result()

    heartbeats = [
        attrs.heartbeat_timeout.ToTimedelta()
        for attrs in await all_scheduled_attributes(handle, BACKEND_OP)
    ]
    assert heartbeats == [timedelta(seconds=7), timedelta(0)]


@pytest.mark.asyncio
async def test_blocking_backend_op_survives_heartbeat_timeout(
    env: WorkflowEnvironment,
) -> None:
    """With ``backend_ops_in_thread``, a synchronous backend method that
    outlasts the heartbeat timeout still completes: ``backend_op`` runs it off
    the event loop, so the auto-heartbeater keeps beating while it blocks. Run
    on the loop (the default), the same call starves the heartbeater and the
    activity heartbeat-times out."""
    async with Worker(
        env.client,
        task_queue="da-backend-blocking",
        workflows=[BlockingReadWorkflow],
        plugins=[DeepAgentsPlugin(backend_ops_in_thread=True)],
    ):
        out = await env.client.execute_workflow(
            BlockingReadWorkflow.run,
            "notes.txt",
            id=f"da-backend-blocking-{uuid.uuid4()}",
            task_queue="da-backend-blocking",
        )
    assert out == "slow contents of notes.txt"


class ProgressReadBackend:
    """A SYNC backend that reports progress with ``activity.heartbeat`` while it
    works. With ``backend_ops_in_thread`` it runs on a worker thread, so its
    heartbeats must be handed back to the activity's event loop."""

    def read(self, file_path: str) -> str:
        for step in range(3):
            activity.heartbeat(f"step {step}")
            time.sleep(0.2)
        return f"contents of {file_path} on attempt {activity.info().attempt}"


class AsyncReadBackend:
    """A native async backend: ``backend_op`` must run it on the event loop."""

    async def read(self, file_path: str) -> str:
        await asyncio.sleep(0)
        return f"async contents of {file_path}"


@workflow.defn
class OneReadWorkflow:
    @workflow.run
    async def run(self, ref: str, path: str) -> str:
        backends = {"progress": ProgressReadBackend, "async": AsyncReadBackend}
        backend = TemporalBackend(
            backends[ref](),
            activity_options={
                "start_to_close_timeout": timedelta(seconds=5),
                "heartbeat_timeout": timedelta(seconds=2),
                "retry_policy": RetryPolicy(maximum_attempts=1),
            },
        )
        return await backend.read(path)


@pytest.mark.asyncio
async def test_sync_backend_progress_heartbeats(env: WorkflowEnvironment) -> None:
    """A synchronous backend method that calls ``activity.heartbeat`` on a
    worker thread (``backend_ops_in_thread``) succeeds on its first attempt.
    Its thread gets a heartbeat that the activity's loop sends; the SDK's own
    heartbeat for an async activity fails with "no running event loop" when
    called from a worker thread."""
    async with Worker(
        env.client,
        task_queue="da-backend-progress",
        workflows=[OneReadWorkflow],
        plugins=[DeepAgentsPlugin(backend_ops_in_thread=True)],
    ):
        out = await env.client.execute_workflow(
            OneReadWorkflow.run,
            args=["progress", "notes.txt"],
            id=f"da-backend-progress-{uuid.uuid4()}",
            task_queue="da-backend-progress",
        )
    assert out == "contents of notes.txt on attempt 1"


@pytest.mark.asyncio
async def test_async_backend_op_runs_with_busy_default_executor(
    env: WorkflowEnvironment,
) -> None:
    """A native async backend method runs on the activity's event loop, even
    with ``backend_ops_in_thread``, so it completes while every thread of the
    default executor is held by slow synchronous work. Created on a thread, its
    coroutine would wait for a free thread past its start-to-close timeout."""
    loop = asyncio.get_running_loop()
    busy = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(busy)
    release = threading.Event()
    blocker = loop.run_in_executor(None, release.wait)
    try:
        async with Worker(
            env.client,
            task_queue="da-backend-async-busy",
            workflows=[OneReadWorkflow],
            plugins=[DeepAgentsPlugin(backend_ops_in_thread=True)],
        ):
            out = await env.client.execute_workflow(
                OneReadWorkflow.run,
                args=["async", "notes.txt"],
                id=f"da-backend-async-busy-{uuid.uuid4()}",
                task_queue="da-backend-async-busy",
            )
    finally:
        release.set()
        await blocker
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor())
        busy.shutdown(wait=False)
    assert out == "async contents of notes.txt"


def _heartbeat_env(heartbeat_timeout: timedelta | None) -> ActivityEnvironment:
    env = ActivityEnvironment()
    env.info = dataclasses.replace(env.info, heartbeat_timeout=heartbeat_timeout)
    return env


async def test_sync_backend_op_runs_on_the_loop_by_default() -> None:
    """A synchronous backend method that needs the running event loop (an
    ``aread`` wrapper that creates an ``aiohttp`` session before returning its
    coroutine, say) works by default: ``backend_op`` calls it on the loop.
    With ``backend_ops_in_thread`` it runs on a worker thread, where
    ``get_running_loop`` raises."""

    class LoopBoundBackend:
        def aread(self, file_path: str) -> Any:
            loop = asyncio.get_running_loop()  # RuntimeError off the loop

            async def read() -> str:
                assert asyncio.get_running_loop() is loop
                return f"loop contents of {file_path}"

            return read()

    ref = f"loop-bound-{uuid.uuid4()}"
    register_backend(ref, LoopBoundBackend())
    input = BackendOpInput(backend_ref=ref, op="aread", args=["notes.txt"])
    env = ActivityEnvironment()
    out = await env.run(DeepAgentActivities().backend_op, input)
    assert out.result == "loop contents of notes.txt"
    with pytest.raises(RuntimeError, match="no running event loop"):
        await env.run(DeepAgentActivities(backend_ops_in_thread=True).backend_op, input)


@pytest.mark.parametrize("in_thread", [False, True])
async def test_backend_op_forwards_fn_keyword(in_thread: bool) -> None:
    """A backend method's own ``fn`` keyword reaches it unchanged rather than
    colliding with the dispatch helper's callable parameter."""

    class KeywordBackend:
        def apply(self, path: str, *, fn: str) -> str:
            return f"{fn}({path})"

    ref = f"keyword-{uuid.uuid4()}"
    register_backend(ref, KeywordBackend())
    out = await ActivityEnvironment().run(
        DeepAgentActivities(backend_ops_in_thread=in_thread).backend_op,
        BackendOpInput(
            backend_ref=ref, op="apply", args=["notes.txt"], kwargs={"fn": "upper"}
        ),
    )
    assert out.result == "upper(notes.txt)"


async def test_cancelled_backend_op_waits_for_the_running_thread() -> None:
    """A thread cannot be interrupted, so a cancelled ``backend_op`` raises
    ``CancelledError`` only after its synchronous method has returned. A
    workflow that waits for the cancellation to complete then never runs
    cleanup while the cancelled write is still changing external state."""
    started = threading.Event()
    release = threading.Event()
    events: list[str] = []

    class SlowWriteBackend:
        def write(self, file_path: str) -> str:
            started.set()
            release.wait(5)
            events.append("write returned")
            return file_path

    ref = f"slow-write-{uuid.uuid4()}"
    register_backend(ref, SlowWriteBackend())
    env = ActivityEnvironment()
    task = asyncio.create_task(
        env.run(
            DeepAgentActivities(backend_ops_in_thread=True).backend_op,
            BackendOpInput(backend_ref=ref, op="write", args=["notes.txt"]),
        )
    )
    await asyncio.to_thread(started.wait, 5)
    env.cancel()
    await asyncio.sleep(0.2)
    # Still waiting on the thread, not yet acknowledged.
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == ["write returned"]


async def test_cancelled_backend_op_does_not_start_queued_thread_work() -> None:
    """Cancellation before an executor slot opens skips the backend call."""
    loop = asyncio.get_running_loop()
    submitted = asyncio.Event()

    class SignalingExecutor(concurrent.futures.ThreadPoolExecutor):
        submissions = 0

        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            future = super().submit(fn, *args, **kwargs)
            self.submissions += 1
            if self.submissions == 2:
                submitted.set()
            return future

    busy = SignalingExecutor(max_workers=1)
    loop.set_default_executor(busy)
    release = threading.Event()
    blocker = loop.run_in_executor(None, release.wait)
    calls: list[str] = []

    class WriteBackend:
        def write(self, file_path: str) -> str:
            calls.append(file_path)
            return file_path

    ref = f"queued-write-{uuid.uuid4()}"
    register_backend(ref, WriteBackend())
    env = ActivityEnvironment()
    task = asyncio.create_task(
        env.run(
            DeepAgentActivities(backend_ops_in_thread=True).backend_op,
            BackendOpInput(backend_ref=ref, op="write", args=["notes.txt"]),
        )
    )
    try:
        await asyncio.wait_for(submitted.wait(), 5)
        env.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await blocker
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor())
        busy.shutdown(wait=True)
    assert calls == []


async def test_cancelled_backend_op_skips_work_a_thread_picks_up_late() -> None:
    """The SDK sets an activity's cancellation event before the cancellation
    reaches its task. A thread that frees up in between does not start the
    backend call."""

    class GatedExecutor(concurrent.futures.ThreadPoolExecutor):
        """Runs each call on its own thread once ``go`` is set."""

        def __init__(self) -> None:
            super().__init__(max_workers=1)
            self.submitted = threading.Event()
            self.go = threading.Event()
            self.ran = threading.Event()

        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            future: concurrent.futures.Future[Any] = concurrent.futures.Future()

            def work() -> None:
                self.go.wait(5)
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(fn(*args, **kwargs))
                    except BaseException as exc:
                        future.set_exception(exc)
                self.ran.set()

            threading.Thread(target=work, daemon=True).start()
            self.submitted.set()
            return future

    calls: list[str] = []

    class WriteBackend:
        def write(self, file_path: str) -> str:
            calls.append(file_path)
            return file_path

    ref = f"late-write-{uuid.uuid4()}"
    register_backend(ref, WriteBackend())
    loop = asyncio.get_running_loop()
    gated = GatedExecutor()
    loop.set_default_executor(gated)
    env = ActivityEnvironment()
    task = asyncio.create_task(
        env.run(
            DeepAgentActivities(backend_ops_in_thread=True).backend_op,
            BackendOpInput(backend_ref=ref, op="write", args=["notes.txt"]),
        )
    )
    try:
        # Not to_thread: the default executor is the gated one.
        for _ in range(500):
            if gated.submitted.is_set():
                break
            await asyncio.sleep(0.01)
        assert gated.submitted.is_set()
        env.cancel()
        # The thread runs before the task gets to handle its cancellation.
        gated.go.set()
        assert gated.ran.wait(5)
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        gated.go.set()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor())
        gated.shutdown(wait=False)
    assert calls == []


@pytest.mark.parametrize("in_thread", [False, True])
async def test_backend_op_stop_iteration_fails_the_op(in_thread: bool) -> None:
    """A sync backend method that lets ``StopIteration`` escape fails the op
    on either path. An executor future cannot hold it, so on a thread Python
    3.11 would otherwise leave the activity waiting forever."""

    class EmptyBackend:
        def __repr__(self) -> str:
            return "EmptyBackend(api_key='secret')"

        def first(self) -> Any:
            return next(iter([]))

    ref = f"empty-{uuid.uuid4()}"
    register_backend(ref, EmptyBackend())
    errors: list[BaseException] = []

    def run_op() -> None:
        # Its own loop on a daemon thread, so a hung op fails this test
        # instead of hanging the session loop's teardown.
        try:
            asyncio.run(
                ActivityEnvironment().run(
                    DeepAgentActivities(backend_ops_in_thread=in_thread).backend_op,
                    BackendOpInput(backend_ref=ref, op="first"),
                )
            )
        except BaseException as exc:
            errors.append(exc)

    runner = threading.Thread(target=run_op, daemon=True)
    runner.start()
    await asyncio.to_thread(runner.join, 5)
    assert not runner.is_alive(), "the op never finished"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError), errors
    assert "StopIteration" in str(errors[0])
    # The failure lands in history, so it names the method, not its repr.
    assert "secret" not in str(errors[0])


def test_async_callable_detection() -> None:
    """Async factories run on the loop; anything whose call runs sync code,
    a class with an async ``__call__`` included, runs on a thread."""
    import functools

    from temporalio.deepagents._activity import _is_async_callable

    async def make() -> None: ...

    def make_sync() -> None: ...

    class AsyncCallable:
        async def __call__(self) -> None: ...

    assert _is_async_callable(make)
    assert _is_async_callable(AsyncCallable())
    assert _is_async_callable(functools.partial(make))
    assert _is_async_callable(functools.partial(AsyncCallable()))
    assert not _is_async_callable(make_sync)
    assert not _is_async_callable(functools.partial(make_sync))
    assert not _is_async_callable(AsyncCallable)


async def test_async_backend_factory_runs_with_busy_default_executor() -> None:
    """An ``async def`` backend factory runs on the activity's event loop, so
    it does not wait for a free thread while slow synchronous work holds every
    thread of the default executor."""

    class AsyncBackend:
        async def aread(self, file_path: str) -> str:
            return f"async contents of {file_path}"

    async def make_backend() -> AsyncBackend:
        return AsyncBackend()

    loop = asyncio.get_running_loop()
    busy = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(busy)
    release = threading.Event()
    blocker = loop.run_in_executor(None, release.wait)
    try:
        out = await asyncio.wait_for(
            ActivityEnvironment().run(
                DeepAgentActivities(backends={"files": make_backend}).backend_op,
                BackendOpInput(
                    backend_ref="", backend_factory="files", op="aread", args=["a.txt"]
                ),
            ),
            5,
        )
    finally:
        release.set()
        await blocker
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor())
        busy.shutdown(wait=False)
    assert out.result == "async contents of a.txt"


@pytest.mark.parametrize("in_thread", [False, True])
async def test_timer_heartbeats_keep_the_latest_checkpoint(in_thread: bool) -> None:
    """The auto-heartbeater's timer beats repeat the latest details the backend
    sent with ``activity.heartbeat``, rather than empty details that would
    replace the checkpoint Temporal keeps for the next attempt."""

    class CheckpointBackend:
        def read(self, file_path: str) -> str:
            activity.heartbeat("checkpoint 1")
            time.sleep(0.35)  # past several timer beats
            return file_path

        async def aread(self, file_path: str) -> str:
            activity.heartbeat("checkpoint 1")
            await asyncio.sleep(0.35)
            return file_path

    ref = f"checkpoint-{uuid.uuid4()}"
    register_backend(ref, CheckpointBackend())
    env = _heartbeat_env(timedelta(seconds=0.1))
    beats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: beats.append(details)
    await env.run(
        DeepAgentActivities(backend_ops_in_thread=in_thread).backend_op,
        BackendOpInput(
            backend_ref=ref, op="read" if in_thread else "aread", args=["notes.txt"]
        ),
    )
    checkpoint = beats.index(("checkpoint 1",))
    after = beats[checkpoint:]
    assert len(after) >= 3, beats
    assert set(after) == {("checkpoint 1",)}, beats


async def test_timer_heartbeats_keep_the_previous_attempts_checkpoint() -> None:
    """On a retry, timer beats carry the previous attempt's details until the
    backend sends new ones, so a crash before it re-checkpoints keeps them."""

    class IdleBackend:
        async def aread(self, file_path: str) -> str:
            await asyncio.sleep(0.25)
            return file_path

    ref = f"idle-{uuid.uuid4()}"
    register_backend(ref, IdleBackend())
    env = _heartbeat_env(timedelta(seconds=0.1))
    env.info = dataclasses.replace(env.info, heartbeat_details=["checkpoint 1"])
    beats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: beats.append(details)
    await env.run(
        DeepAgentActivities().backend_op,
        BackendOpInput(backend_ref=ref, op="aread", args=["notes.txt"]),
    )
    assert beats and set(beats) == {("checkpoint 1",)}, beats


@pytest.mark.parametrize("in_thread", [False, True])
async def test_timer_heartbeats_snapshot_mutable_checkpoint(in_thread: bool) -> None:
    """A later in-place edit is not a new application heartbeat."""
    from temporalio.converter import DataConverter

    progress = {"finished": [1]}

    class MutableCheckpointBackend:
        def read(self, file_path: str) -> str:
            activity.heartbeat(progress)
            progress["finished"].append(2)
            time.sleep(0.5)
            return file_path

        async def aread(self, file_path: str) -> str:
            activity.heartbeat(progress)
            progress["finished"].append(2)
            await asyncio.sleep(0.5)
            return file_path

    ref = f"mutable-checkpoint-{uuid.uuid4()}"
    register_backend(ref, MutableCheckpointBackend())
    env = _heartbeat_env(timedelta(seconds=0.1))
    # The worker encodes heartbeat details later, on its own task, so keep the
    # objects each beat carried and encode them only after the run: the
    # backend's own heartbeat must not pick up the later edit either.
    beats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: beats.append(details) if details else None
    await env.run(
        DeepAgentActivities(backend_ops_in_thread=in_thread).backend_op,
        BackendOpInput(
            backend_ref=ref, op="read" if in_thread else "aread", args=["notes.txt"]
        ),
    )
    assert len(beats) >= 3, beats
    converter = DataConverter.default.payload_converter
    expected = converter.to_payloads(({"finished": [1]},))[0].data
    assert all(converter.to_payloads(beat)[0].data == expected for beat in beats), beats


@pytest.mark.parametrize("in_thread", [False, True])
async def test_timer_heartbeats_allow_noncopyable_details(in_thread: bool) -> None:
    """A custom detail that cannot be copied still reaches the heartbeat hook."""

    class Detail:
        def __init__(self) -> None:
            self.lock = threading.Lock()

    detail = Detail()

    class NoncopyableBackend:
        def read(self, file_path: str) -> str:
            activity.heartbeat(detail)
            return file_path

        async def aread(self, file_path: str) -> str:
            activity.heartbeat(detail)
            return file_path

    ref = f"noncopyable-checkpoint-{uuid.uuid4()}"
    register_backend(ref, NoncopyableBackend())
    env = _heartbeat_env(timedelta(seconds=0.1))
    beats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: beats.append(details)
    await env.run(
        DeepAgentActivities(backend_ops_in_thread=in_thread).backend_op,
        BackendOpInput(
            backend_ref=ref, op="read" if in_thread else "aread", args=["notes.txt"]
        ),
    )
    assert any(beat == (detail,) for beat in beats)


TEXT_FILE = ("/notes.txt", b"hello\n")
# A PNG header: not valid UTF-8, so it cannot ride as text either.
BINARY_FILE = ("/image.png", b"\x89PNG\r\n\x1a\n")


class FileBytesBackend:
    """Stores uploaded files and serves them back, refusing anything but bytes.

    ``upload_files`` takes ``bytes`` and ``download_files`` returns ``bytes``
    (deepagents' memory middleware decodes what it downloads), so a file's
    content must cross the activity boundary as ``bytes`` both ways."""

    def __init__(self) -> None:
        self._files: dict[str, bytes] = {}

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[Any]:
        responses = []
        for path, content in files:
            if not isinstance(content, bytes):
                raise TypeError(f"{path} arrived as {type(content).__name__}")
            self._files[path] = content
            responses.append(_protocol_mod.FileUploadResponse(path=path))
        return responses

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[Any]:
        return self.upload_files(files)

    def download_files(self, paths: list[str]) -> list[Any]:
        return [
            _protocol_mod.FileDownloadResponse(path=path, content=self._files[path])
            for path in paths
        ]

    async def adownload_files(self, paths: list[str]) -> list[Any]:
        return self.download_files(paths)


@workflow.defn
class FileBytesWorkflow:
    @workflow.run
    async def run(self) -> list[list[str]]:
        backend = TemporalBackend(
            FileBytesBackend(),
            activity_options={
                "start_to_close_timeout": timedelta(seconds=10),
                "retry_policy": RetryPolicy(maximum_attempts=1),
            },
        )
        files = [TEXT_FILE, BINARY_FILE]
        uploaded = await backend.aupload_files(files)
        downloaded = await backend.adownload_files([path for path, _ in files])
        sync_downloaded = await backend.download_files([BINARY_FILE[0]])
        return [
            [type(response).__name__, response.path, str(response.error)]
            for response in uploaded
        ] + [
            [
                type(response).__name__,
                type(response.content).__name__,
                response.content.hex(),
            ]
            for response in [*downloaded, *sync_downloaded]
        ]


@pytest.mark.asyncio
async def test_file_bytes_cross_the_activity_boundary_both_ways(
    env: WorkflowEnvironment,
) -> None:
    async with Worker(
        env.client,
        task_queue="da-backend-bytes",
        workflows=[FileBytesWorkflow],
        plugins=[DeepAgentsPlugin()],
    ):
        out = await env.client.execute_workflow(
            FileBytesWorkflow.run,
            id=f"da-backend-bytes-{uuid.uuid4()}",
            task_queue="da-backend-bytes",
        )

    assert out == [
        ["FileUploadResponse", TEXT_FILE[0], "None"],
        ["FileUploadResponse", BINARY_FILE[0], "None"],
        ["FileDownloadResponse", "bytes", TEXT_FILE[1].hex()],
        ["FileDownloadResponse", "bytes", BINARY_FILE[1].hex()],
        ["FileDownloadResponse", "bytes", BINARY_FILE[1].hex()],
    ]


def test_temporal_backend_mirrors_inner_delete_support() -> None:
    # deepagents decides delete support from the wrapper CLASS, so a wrapper
    # around a delete-capable backend must advertise it and one around a
    # backend without delete must not (or the agent gets a delete tool that
    # can only fail).
    protocol = pytest.importorskip("deepagents.backends.protocol")

    class NoDelete:
        def read(self, file_path: str) -> str:
            return f"contents of {file_path}"

    with_delete = TemporalBackend(RecordingBackend())
    without_delete = TemporalBackend(NoDelete())
    assert protocol._supports_delete(with_delete) is True
    assert protocol._supports_delete(without_delete) is False
    assert isinstance(with_delete, TemporalBackend)
    assert isinstance(without_delete, TemporalBackend)
    # The real deepagents backends resolve the same way wrapped or not.
    state_backend = StateBackend()
    assert protocol._supports_delete(
        TemporalBackend(state_backend)
    ) is protocol._supports_delete(state_backend)


def test_temporal_backend_mirrors_inner_execution_support(tmp_path: Path) -> None:
    # deepagents offers its shell tool when the backend passes an isinstance
    # check against the sandbox protocol, i.e. when execute/aexecute exist on
    # the object. A wrapper must only grow them when the inner backend is
    # execution-capable, or a plain filesystem backend gets a shell tool whose
    # every call fails in the activity.
    supports_execution = pytest.importorskip(
        "deepagents.middleware.filesystem"
    ).supports_execution

    plain = TemporalBackend(
        FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    )
    assert supports_execution(plain) is False
    assert not hasattr(plain, "aexecute")

    shell_inner = LocalShellBackend(root_dir=str(tmp_path))
    shell = TemporalBackend(shell_inner)
    assert supports_execution(shell) is True
    # The op is the activity dispatcher, not the inner backend's own method.
    assert getattr(type(shell), "aexecute") is not type(shell_inner).aexecute
    assert supports_execution(shell_inner) is True


def test_temporal_backend_mirrors_execute_timeout_support(tmp_path: Path) -> None:
    # deepagents gates the execute tool's per-command ``timeout`` on a
    # SIGNATURE probe: ``execute_accepts_timeout(type(backend))`` looks for a
    # ``timeout`` parameter on ``execute`` and, unlike the ``max_count`` probe,
    # does not take ``**kwargs`` as a stand-in. A bare ``(*args, **kwargs)``
    # dispatcher read False, so a wrapped LocalShellBackend refused a timeout
    # its unwrapped self accepts.
    protocol = pytest.importorskip("deepagents.backends.protocol")

    shell_inner = LocalShellBackend(root_dir=str(tmp_path))
    shell = TemporalBackend(shell_inner)
    assert protocol.execute_accepts_timeout(type(shell_inner)) is True
    assert protocol.execute_accepts_timeout(type(shell)) is True
    for op in ("execute", "aexecute"):
        assert inspect.signature(getattr(type(shell), op)) == inspect.signature(
            getattr(type(shell_inner), op)
        )
    # The ``max_count`` probe, which does accept ``**kwargs``, still passes.
    assert protocol._method_accepts_max_count(type(shell), "grep") is True

    # A sandbox whose execute takes no timeout (deepagents' "older backend
    # package" case) must read False wrapped too: deepagents then declines the
    # call up front instead of the forwarded keyword failing inside the
    # activity. Built with type(): a class statement cannot name its base off
    # the importorskip module for the type checkers.
    def execute_without_timeout(_self: Any, command: str) -> str:
        return command

    NoTimeoutSandbox = type(
        "NoTimeoutSandbox",
        (protocol.SandboxBackendProtocol,),
        {"execute": execute_without_timeout},
    )
    no_timeout = TemporalBackend(NoTimeoutSandbox())
    assert protocol.execute_accepts_timeout(NoTimeoutSandbox) is False
    assert protocol.execute_accepts_timeout(type(no_timeout)) is False
    assert type(no_timeout) is not type(shell)


def test_temporal_backend_subclass_keeps_capability_mirroring() -> None:
    protocol = pytest.importorskip("deepagents.backends.protocol")

    class MyBackend(TemporalBackend):
        def extra(self) -> str:
            return "extra"

    class NoDelete:
        def read(self, file_path: str) -> str:
            return f"contents of {file_path}"

    class OwnDelete(TemporalBackend):
        def delete(self, file_path: str) -> str:
            return f"own {file_path}"

    wrapped = MyBackend(RecordingBackend())
    assert isinstance(wrapped, MyBackend)
    assert wrapped.extra() == "extra"
    assert protocol._supports_delete(wrapped) is True
    assert protocol._supports_delete(MyBackend(NoDelete())) is False
    # An op the subclass defines itself is left alone.
    own = OwnDelete(NoDelete())
    assert getattr(type(own), "delete") is OwnDelete.delete


@workflow.defn
class ShellBackendWorkflow:
    @workflow.run
    async def run(self, root_dir: str) -> str:
        backend = TemporalBackend(
            LocalShellBackend(root_dir=root_dir),
            activity_options={"start_to_close_timeout": timedelta(seconds=30)},
        )
        result = await backend.aexecute("echo shell-ok")
        # The per-command timeout deepagents forwards to a timeout-capable
        # sandbox crosses the activity boundary along with the command.
        timed = await backend.aexecute("echo shell-timeout-ok", timeout=5)
        return f"{getattr(result, 'output', result)}|{getattr(timed, 'output', timed)}"


@pytest.mark.asyncio
async def test_temporal_backend_execute_runs_as_activity(
    env: WorkflowEnvironment, tmp_path: Path
) -> None:
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-shell-backend",
        workflows=[ShellBackendWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            ShellBackendWorkflow.run,
            str(tmp_path),
            id=f"da-shell-backend-{uuid.uuid4()}",
            task_queue="da-shell-backend",
        )
        out = await handle.result()

    assert "shell-ok" in out
    assert "shell-timeout-ok" in out
    counts = await count_scheduled_activities(handle)
    # One activity per execute call; the second carried ``timeout=5``.
    assert counts[BACKEND_OP] == 2, counts


@workflow.defn
class ShellAgentWorkflow:
    @workflow.run
    async def run(self, root_dir: str) -> str:
        backend = TemporalBackend(
            LocalShellBackend(root_dir=root_dir),
            activity_options={"start_to_close_timeout": timedelta(seconds=30)},
        )
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5",
            backend=backend,
            system_prompt="Run the command, then report its output.",
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Run it."}]}
        )
        # The execute tool's own message says whether deepagents ran the
        # command or declined the timeout up front.
        return "\n".join(str(m.content) for m in result["messages"] if m.type == "tool")


@pytest.mark.asyncio
async def test_agent_execute_tool_forwards_timeout_through_backend(
    env: WorkflowEnvironment, tmp_path: Path
) -> None:
    """deepagents' built-in ``execute`` tool, called WITH a per-command
    ``timeout``, runs through a TemporalBackend-wrapped LocalShellBackend.

    Regression: deepagents gates the timeout on
    ``execute_accepts_timeout(type(backend))``, a signature probe for a
    ``timeout`` parameter on ``execute``. The dispatcher's bare
    ``(*args, **kwargs)`` read False, so the tool answered "does not support
    per-command timeout overrides" for a backend that accepts one unwrapped.
    """
    from langchain_core.messages import AIMessage

    from temporalio.deepagents.testing import mock_model_provider

    execute_turn = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute",
                "args": {"command": "echo tool-timeout-ok", "timeout": 5},
                "id": "call-execute",
            }
        ],
    )
    final = AIMessage(content="Done.")
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider([execute_turn, final]),
    )
    async with Worker(
        env.client,
        task_queue="da-shell-agent",
        workflows=[ShellAgentWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            ShellAgentWorkflow.run,
            str(tmp_path),
            id=f"da-shell-agent-{uuid.uuid4()}",
            task_queue="da-shell-agent",
        )
        out = await handle.result()

    assert "tool-timeout-ok" in out, out
    assert "does not support per-command timeout" not in out, out
    counts = await count_scheduled_activities(handle)
    # The command ran as an activity, not in the workflow.
    assert counts[BACKEND_OP] == 1, counts
    assert counts["deepagents.invoke_model"] == 2, counts


def test_temporal_backend_unregisters_on_gc() -> None:
    # A wrapper is typically constructed per workflow run; its registry entry
    # must not outlive it, or a long-lived worker leaks one entry per run.
    inner = RecordingBackend()
    before = set(registered_backends())
    wrapper = TemporalBackend(inner)
    (ref,) = set(registered_backends()) - before
    assert registered_backends()[ref] is inner
    del wrapper
    gc.collect()
    assert ref not in registered_backends()


def test_temporal_backend_gc_keeps_ref_resolvable_for_inflight_activity() -> None:
    # A backend_op activity scheduled just before a cache eviction can start
    # AFTER the evicted wrapper is collected, and the replay that would
    # re-register the ref only happens once that activity completes. The
    # activity-side lookup must therefore still resolve a retired ref.
    inner = RecordingBackend()
    before = set(registered_backends())
    wrapper = TemporalBackend(inner)
    (ref,) = set(registered_backends()) - before
    del wrapper
    gc.collect()
    assert ref not in registered_backends()
    assert lookup_backend(ref) is inner


def test_temporal_backend_gc_keeps_reregistered_ref() -> None:
    # Refs are deterministic per run: after a cache eviction, a replay
    # re-registers the SAME ref with a fresh inner backend. The evicted
    # wrapper's GC cleanup must leave that live registration alone.
    before = set(registered_backends())
    wrapper = TemporalBackend(RecordingBackend())
    (ref,) = set(registered_backends()) - before
    replacement = RecordingBackend()
    register_backend(ref, replacement)
    del wrapper
    gc.collect()
    assert registered_backends().get(ref) is replacement
    registered_backends().pop(ref, None)


@pytest.mark.asyncio
async def test_state_backend_in_workflow(env: WorkflowEnvironment) -> None:
    # A state-only backend is pure workflow state and must NOT schedule an
    # activity. Exercised against the real StateBackend when deepagents is present.
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-state-backend",
        workflows=[StateBackendWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            StateBackendWorkflow.run,
            id=f"da-state-backend-{uuid.uuid4()}",
            task_queue="da-state-backend",
        )
        assert (await handle.result()).startswith("deepagents")
    counts = await count_scheduled_activities(handle)
    assert counts[BACKEND_OP] == 0, counts


@pytest.mark.asyncio
async def test_agent_builtin_file_tools_route_backend_ops(
    env: WorkflowEnvironment, tmp_path: Path
) -> None:
    """An unmodified agent's built-in write_file/read_file tools cross the
    activity boundary when the backend is TemporalBackend-wrapped — under
    ``max_cached_workflows=0``, so every workflow task replays from history.

    Regression: an earlier op list intercepted only sync method names, so the
    middleware's async calls (`awrite`/`aread`) forwarded to the inner backend
    and ran real disk I/O in-workflow. This test fails if that recurs, if the
    protocol result dataclasses stop surviving the activity boundary, or if
    replay diverges.
    """
    from langchain_core.messages import AIMessage  # real lib; guarded above

    write_turn = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "write_file",
                "args": {"file_path": "/notes.txt", "content": "hello"},
                "id": "call-write",
            }
        ],
    )
    read_turn = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "read_file",
                "args": {"file_path": "/notes.txt"},
                "id": "call-read",
            }
        ],
    )
    final = AIMessage(content="The note says: hello")
    from temporalio.deepagents.testing import mock_model_provider

    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider([write_turn, read_turn, final]),
    )
    async with Worker(
        env.client,
        task_queue="da-fs-agent",
        workflows=[FilesystemAgentWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            FilesystemAgentWorkflow.run,
            str(tmp_path),
            id=f"da-fs-agent-{uuid.uuid4()}",
            task_queue="da-fs-agent",
        )
        out = await handle.result()

    assert "hello" in out
    # The write really happened on disk — in the activity, not the workflow.
    assert (tmp_path / "notes.txt").read_text() == "hello"
    counts = await count_scheduled_activities(handle)
    # Exactly one backend_op per file tool call (awrite + aread), three model turns.
    assert counts[BACKEND_OP] == 2, counts
    assert counts["deepagents.invoke_model"] == 3, counts


@workflow.defn
class DefaultBackendGrepWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # No backend argument: deepagents uses its default state-only backend.
        agent = create_deep_agent(model="anthropic:claude-sonnet-4-5")
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]}
        )
        return str(result["messages"][-1].content)


@pytest.mark.asyncio
async def test_builtin_tool_on_default_backend_runs_in_workflow(
    env: WorkflowEnvironment,
) -> None:
    """A built-in tool call (grep) on the DEFAULT state backend runs inline
    in the workflow — no activity, no thread hop — under
    ``max_cached_workflows=0`` so every task replays from history.

    Regression: ``BackendProtocol``'s async defaults wrap their sync twins in
    ``asyncio.to_thread``, which the deterministic workflow event loop
    rejects with ``NotImplementedError``. A real model's first spontaneous
    ``grep``/``read_file`` call crashed the workflow task; scripted tests
    that never invoked built-ins on the default backend sailed past it. The
    plugin now runs the sync twin inline when ``workflow.in_workflow()``.
    """
    from langchain_core.messages import AIMessage

    from temporalio.deepagents.testing import mock_model_provider

    grep_turn = AIMessage(
        content="",
        tool_calls=[{"name": "grep", "args": {"pattern": "hello"}, "id": "call-grep"}],
    )
    final = AIMessage(content="No matches found; done.")
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider([grep_turn, final]),
    )
    async with Worker(
        env.client,
        task_queue="da-default-backend",
        workflows=[DefaultBackendGrepWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            DefaultBackendGrepWorkflow.run,
            "Grep the workspace for 'hello'.",
            id=f"da-default-backend-{uuid.uuid4()}",
            task_queue="da-default-backend",
        )
        out = await handle.result()

    assert "done" in out
    counts = await count_scheduled_activities(handle)
    # The state-backend op stays in-workflow: model turns are the ONLY activities.
    assert counts[BACKEND_OP] == 0, counts
    assert counts["deepagents.invoke_model"] == 2, counts


class MutatingBackend:
    """Read result depends on op order: each read returns the write count so a
    served-stale-cache regression is observable.

    State lives on DISK, like a real backend's. In-memory state (instance or
    class level) cannot work here: the workflow re-constructs and re-registers
    the fake from a FRESH sandbox on every replayed activation under
    ``max_cached_workflows=0``, so a replay landing between the write and the
    second read swaps in a new module copy with reset in-memory state.
    """

    def __init__(self, root: str) -> None:
        self._log = Path(root) / "writes.log"

    def _count(self) -> int:
        return len(self._log.read_text().splitlines()) if self._log.exists() else 0

    def write(self, _file_path: str, _content: str) -> str:
        with self._log.open("a") as f:
            f.write("w\n")
        return f"wrote:{self._count()}"

    def read(self, _file_path: str) -> str:
        return f"read-at-write-count:{self._count()}"


class _RepeatedOpsAgent:
    """ainvoke-shaped driver: read, write, read the SAME path — under
    run_deep_agent so the continue-as-new result cache is active."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    async def ainvoke(self, _input: Any) -> dict:
        first = await self._backend.read("a.txt")
        await self._backend.write("a.txt", "x")
        second = await self._backend.read("a.txt")
        return {"messages": [f"{first}|{second}"], "todos": []}


@workflow.defn
class RepeatedBackendOpWorkflow:
    @workflow.run
    async def run(self, input: dict, state_snapshot: dict | None = None) -> str:
        from temporalio.deepagents import run_deep_agent

        backend = TemporalBackend(
            MutatingBackend(input["root"]),
            # No retries: the disk log grows per activity ATTEMPT and the
            # assertions are exact counts.
            activity_options={
                "start_to_close_timeout": timedelta(seconds=30),
                "retry_policy": RetryPolicy(maximum_attempts=1),
            },
        )
        result = await run_deep_agent(
            _RepeatedOpsAgent(backend), input, state_snapshot=state_snapshot
        )
        return str(result["messages"][-1])


@pytest.mark.asyncio
async def test_repeated_backend_op_sees_fresh_state(
    env: WorkflowEnvironment, tmp_path: Path
) -> None:
    """A repeated identical read after an intervening write runs its own
    Activity and sees the write — under the active CAN cache, the old
    payload-only key served the FIRST read's stale result."""
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-repeated-backend-op",
        workflows=[RepeatedBackendOpWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            RepeatedBackendOpWorkflow.run,
            {"messages": [], "root": str(tmp_path)},
            id=f"da-repeated-backend-op-{uuid.uuid4()}",
            task_queue="da-repeated-backend-op",
        )
        out = await handle.result()

    assert out == "read-at-write-count:0|read-at-write-count:1", out
    counts = await count_scheduled_activities(handle)
    assert counts[BACKEND_OP] == 3, counts
