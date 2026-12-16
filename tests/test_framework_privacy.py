"""Exercise the real Agent entry point without starting MaaFramework or a socket."""
import sys
from unittest.mock import Mock, call

import pytest

from maapetit.agent import main as agent


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    sdk = Mock()
    sdk.tasker.set_save_on_error.return_value = True
    monkeypatch.setattr(agent, "Tasker", sdk.tasker)
    monkeypatch.setattr(agent, "AgentServer", sdk.server)
    monkeypatch.setattr(agent, "configure_agent_log_rotation", Mock())
    monkeypatch.setattr(agent, "data_dir", tmp_path)
    monkeypatch.setattr(sys, "argv", ["agent", "offline"])
    return sdk


def test_agent_disables_only_native_error_capture_before_serving(tmp_path, sdk):
    agent.main()
    assert sdk.mock_calls == [
        call.tasker.set_log_dir(str(tmp_path / "debug" / "agent")),
        call.tasker.set_save_on_error(False),
        call.server.start_up("offline"),
        call.server.join(),
        call.server.shut_down(),
    ]


def test_agent_does_not_serve_if_disabling_raw_capture_fails(sdk):
    sdk.tasker.set_save_on_error.return_value = False
    with pytest.raises(RuntimeError, match="SaveOnError"):
        agent.main()
    sdk.server.start_up.assert_not_called()
