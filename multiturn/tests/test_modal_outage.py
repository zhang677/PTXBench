"""Offline checks that a network outage neither stops a Modal experiment nor strands its sandbox."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip('modal')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'multiturn/modal'), str(ROOT / 'ptxbench-eval/src')]
import run_modal_coding_agent as m  # noqa: E402


@pytest.fixture
def clock(monkeypatch):
    """Fake launcher clock: sleeping advances it instantly."""
    fake = SimpleNamespace(now=0.0, sleeps=[])
    def sleep(seconds):
        fake.sleeps.append(seconds)
        fake.now += seconds
    monkeypatch.setattr(m, 'time', SimpleNamespace(monotonic=lambda: fake.now, sleep=sleep))
    return fake


def outage():
    from modal.exception import ConnectionError
    return ConnectionError('[Errno -2] Name or service not known')


def owned_backend(**methods):
    backend = m.ModalBackend({'modal': {}}, None)
    backend.sandbox = Mock(object_id='sb-test', **methods)
    return backend


def test_short_outage_is_tolerated_and_the_limit_restarts_after_recovery(clock):
    backend = owned_backend()
    for _ in range(2):
        backend.sandbox.poll.side_effect = outage()
        backend.check()
        clock.now += m.MODAL_OUTAGE_SECONDS - 1
        backend.check()
        backend.sandbox.poll.side_effect = [None]
        backend.check()


def test_long_outage_stops_the_experiment(clock):
    backend = owned_backend(poll=Mock(side_effect=outage()))
    backend.check()
    clock.now += m.MODAL_OUTAGE_SECONDS
    with pytest.raises(RuntimeError, match='unreachable'):
        backend.check()


def test_real_exit_and_unrelated_errors_stop_immediately(clock):
    from modal.exception import NotFoundError
    with pytest.raises(RuntimeError, match='exited'):
        owned_backend(poll=Mock(return_value=1)).check()
    with pytest.raises(NotFoundError):
        owned_backend(poll=Mock(side_effect=NotFoundError('gone'))).check()


def test_release_retries_until_termination_is_confirmed(clock, capsys):
    # Two failed calls, then a termination whose confirmation is lost, then success.
    backend = owned_backend(terminate=Mock(side_effect=[outage(), outage(), 137, 137]),
                            poll=Mock(side_effect=[outage(), 137]))
    sandbox = backend.sandbox
    backend.release()
    assert backend.sandbox is None
    assert sandbox.terminate.call_count == 4
    assert clock.sleeps == [2, 4, 8]
    assert 'STILL BILLING' not in capsys.readouterr().err


def test_release_gives_up_loudly_and_keeps_ownership(clock, capsys):
    from modal.exception import ConnectionError
    backend = owned_backend(terminate=Mock(side_effect=outage()))
    with pytest.raises(ConnectionError):
        backend.release()
    assert backend.sandbox is not None
    assert m.MODAL_RELEASE_SECONDS - 60 <= clock.now <= m.MODAL_RELEASE_SECONDS
    assert 'sb-test may be STILL BILLING' in capsys.readouterr().err


def test_nonresumable_path_survives_an_outage_and_retries_cleanup(tmp_path, monkeypatch, clock):
    config = {'agent': 'codex', 'experiment_root': str(tmp_path / 'experiment'),
              'gateway_url': 'http://127.0.0.1:18999', 'gateway_image': 'gateway',
              'modal': {'gpu': 'B200', 'timeout_seconds': 60, 'ready_timeout_seconds': 60},
              'status_interval_seconds': 30, 'runs': [{'run_id': 'run'}]}
    sandbox = Mock(object_id='sb-test', stdout=iter([]), stderr=iter([]))
    sandbox.tunnels.return_value = {10000: SimpleNamespace(url='https://test.modal.host')}
    sandbox.exec.return_value = Mock(returncode=0)
    sandbox.exec.return_value.stdout.read.return_value = '{}'
    sandbox.poll.side_effect = [outage(), None, 137]
    sandbox.terminate.side_effect = [outage(), 137]
    api = Mock()
    api.enable_output.return_value = nullcontext()
    api.Sandbox.create.return_value = sandbox
    process = Mock(pid=123)
    waiting = subprocess.TimeoutExpired('launch', 30)
    process.wait.side_effect = [waiting, waiting, 0]
    process.poll.return_value = 0
    for name, value in [('build_images', lambda _: None), ('docker_wrapper', lambda *a: None),
                        ('check_gateway_port', lambda *a: None), ('output', lambda *a: ''),
                        ('run', lambda *a, **kw: None), ('wait_ready', lambda *a: None),
                        ('sandbox_image', lambda *a: (None, {})), ('sandbox_start', lambda *a: ''),
                        ('image_metadata', dict)]:
        monkeypatch.setattr(m, name, value)
    monkeypatch.setattr(m.subprocess, 'Popen', lambda *a, **kw: process)
    assert m.execute(config, api) == 0
    assert sandbox.terminate.call_count == 2
