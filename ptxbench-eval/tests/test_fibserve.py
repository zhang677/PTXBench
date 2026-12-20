from unittest.mock import Mock, call

import pytest
import requests

from ptxbench_eval import fibserve
from ptxbench_eval.recovery import ProfileRequestInterrupted


def response(body, status=200):
    result = Mock(status_code=status)
    result.json.return_value = body
    return result


def test_disconnected_polls_retry_same_task_once_per_poll(monkeypatch):
    session = Mock()
    session.post.return_value = response({"task_id": "abc"})
    session.get.side_effect = [
        requests.ConnectionError("remote disconnected"),
        response({"status": "running"}),
        requests.ConnectionError("remote disconnected"),
        response({"status": "completed"}),
    ]
    sleep = Mock()
    monkeypatch.setattr(fibserve.time, "sleep", sleep)
    emit = Mock()
    client = fibserve.FibServeClient("http://profile.test", session=session)

    assert client.submit_and_poll("sanitize", {}, 60, emit) == {"status": "completed"}
    session.post.assert_called_once_with("http://profile.test/sanitize", json={}, timeout=(5, 30))
    assert session.get.call_args_list == [
        call("http://profile.test/tasks/abc?timeout=30", timeout=(5, 40))
    ] * 4
    sleep.assert_called_once_with(1.0)
    assert [c.kwargs["task_id"] for c in emit.call_args_list if c.args[0] == "profile_poll_retry"] == [
        "abc", "abc"
    ]


def test_second_disconnect_falls_back_to_existing_recovery():
    session = Mock()
    session.post.return_value = response({"task_id": "abc"})
    session.get.side_effect = requests.ConnectionError("disconnected")
    client = fibserve.FibServeClient("http://profile.test", session=session)
    with pytest.raises(fibserve.FibServeError, match="task abc poll error") as err:
        client.submit_and_poll("evaluate", {}, 60, Mock())
    assert err.value.retryable and err.value.requires_restart
    assert session.get.call_count == 2
    session.post.assert_called_once()


def test_disconnect_does_not_replay_submission():
    session = Mock()
    session.post.side_effect = requests.ConnectionError("disconnected")
    client = fibserve.FibServeClient("http://profile.test", session=session)
    with pytest.raises(fibserve.FibServeError, match="transport error"):
        client.submit_and_poll("sanitize", {}, 60, Mock())
    session.post.assert_called_once()
    session.get.assert_not_called()


def test_retry_rechecks_recovery_gate():
    session = Mock()
    session.post.return_value = response({"task_id": "abc"})
    session.get.side_effect = requests.ConnectionError("disconnected")
    permit = Mock(side_effect=[None, None, ProfileRequestInterrupted("paused")])
    client = fibserve.FibServeClient("http://profile.test", session=session, request_permit=permit)
    with pytest.raises(fibserve.FibServeError, match="paused"):
        client.submit_and_poll("debug", {}, 60, Mock())
    session.get.assert_called_once()


def test_disconnect_does_not_extend_poll_deadline(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(fibserve.time, "monotonic", clock)
    session = Mock()
    session.post.return_value = response({"task_id": "abc"})

    def disconnect(*args, **kwargs):
        clock.return_value = 60
        raise requests.ConnectionError("disconnected")

    session.get.side_effect = disconnect
    client = fibserve.FibServeClient("http://profile.test", session=session)
    with pytest.raises(fibserve.FibServeError):
        client.submit_and_poll("sanitize", {}, 60, Mock())
    session.get.assert_called_once()


@pytest.mark.parametrize(
    "failure",
    [response({}, 503), response([]), requests.ReadTimeout(), requests.ConnectTimeout(), requests.exceptions.SSLError()],
)
def test_other_poll_errors_are_not_retried(failure):
    session = Mock()
    session.post.return_value = response({"task_id": "abc"})
    session.get.side_effect = [failure]
    client = fibserve.FibServeClient("http://profile.test", session=session)
    with pytest.raises(fibserve.FibServeError):
        client.submit_and_poll("evaluate", {}, 60, Mock())
    session.get.assert_called_once()
