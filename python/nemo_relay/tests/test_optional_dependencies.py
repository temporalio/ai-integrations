"""The plugin loads without the OpenAI Agents SDK, which a LangGraph worker does not install."""

from __future__ import annotations

import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    '''
    import sys


    class Blocked:
        """Make ``agents`` and ``openai`` unimportable, as on an install without the extra."""

        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("agents", "openai"):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None


    sys.meta_path.insert(0, Blocked())

    import temporalio.nemo_relay as relay

    relay.NeMoRelayPlugin(agent_activities=True)
    relay.NeMoRelayInterceptor()
    relay.RelayHttpxTransport()
    for use, needs in (
        (relay.relay_openai_client, "openai"),
        (lambda: __import__("temporalio.nemo_relay.workflow"), "agents"),
    ):
        try:
            use()
        except ModuleNotFoundError as err:
            assert err.name == needs, err
        else:
            raise AssertionError(f"expected to need {needs}")
    print("ok")
    '''
)


def test_plugin_loads_without_the_openai_agents_sdk() -> None:
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
