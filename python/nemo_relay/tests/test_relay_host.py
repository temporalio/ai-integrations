"""The workers of one plugin share Relay's plugin host, which a process has once."""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta

import nemo_relay.plugin as relay_plugin
import pytest

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.nemo_relay import NeMoRelayPlugin
from temporalio.worker import Worker


@activity.defn
async def greet(name: str) -> str:
    """Greet (test double)."""
    return f"hello {name}"


@workflow.defn
class GreetWorkflow:
    @workflow.run
    async def run(self, name: str) -> str:
        return await workflow.execute_activity(
            greet, name, start_to_close_timeout=timedelta(seconds=10)
        )


def _plugged(client: Client) -> Client:
    config = client.config()
    config["plugins"] = [NeMoRelayPlugin(plugin_config=relay_plugin.PluginConfig())]
    return Client(**config)


def _worker(client: Client, task_queue: str) -> Worker:
    return Worker(
        client, task_queue=task_queue, workflows=[GreetWorkflow], activities=[greet]
    )


async def _host_is_active() -> bool:
    """Say whether Relay's host is taken, by trying to take it."""
    try:
        activation = await relay_plugin.initialize(relay_plugin.PluginConfig())
    except RuntimeError as err:
        assert "conflict" in str(err)
        return True
    await activation.close()
    return False


async def test_the_workers_of_one_plugin_share_the_host(client: Client) -> None:
    plugged = _plugged(client)
    first_queue, second_queue = (f"host-{uuid.uuid4()}" for _ in range(2))
    assert not await _host_is_active()
    async with _worker(plugged, first_queue):
        async with _worker(plugged, second_queue):
            # Relay refuses a second activation, so the second worker runs on the first one's.
            greetings = await asyncio.gather(
                *(
                    plugged.execute_workflow(
                        GreetWorkflow.run,
                        name,
                        id=f"wf-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    for name, task_queue in (("a", first_queue), ("b", second_queue))
                )
            )
            assert greetings == ["hello a", "hello b"]
            assert await _host_is_active()
        # One worker stopped. The other still runs, so the host stays.
        assert await _host_is_active()
        assert (
            await plugged.execute_workflow(
                GreetWorkflow.run, "c", id=f"wf-{uuid.uuid4()}", task_queue=first_queue
            )
            == "hello c"
        )
    assert not await _host_is_active()


async def test_a_second_plugin_with_its_own_configuration_cannot_start(
    client: Client,
) -> None:
    first = _plugged(client)
    task_queue = f"host-{uuid.uuid4()}"
    async with _worker(first, task_queue):
        # A worker activates the host before it polls, so after this the first plugin has it.
        await first.execute_workflow(
            GreetWorkflow.run, "a", id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        # Relay refuses the second activation, and the plugin does not run a worker on a
        # host that has another plugin's configuration.
        with pytest.raises(RuntimeError, match="conflict"):
            await _worker(_plugged(client), f"host-{uuid.uuid4()}").run()
    assert not await _host_is_active()
