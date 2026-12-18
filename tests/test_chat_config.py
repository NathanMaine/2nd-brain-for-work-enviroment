"""The chat passage settings fail at start-up with a message that names the setting."""
import importlib

import pytest

from forge import config


def _reload_with(monkeypatch, **env):
    """Reload the config module under *env*; always leave it loaded with the real environment again."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    try:
        importlib.reload(config)
    finally:
        monkeypatch.undo()
        importlib.reload(config)


@pytest.mark.parametrize("name, value", [("CHAT_PASSAGES", "abc"), ("CHAT_PASSAGES", "0"),
                                         ("CHAT_PASSAGES", "-3"), ("CHAT_MAX_PER_DOCUMENT", "x"),
                                         ("CHAT_MAX_PER_DOCUMENT", "-1")])
def test_a_bad_value_names_the_setting(monkeypatch, name, value):
    with pytest.raises(ValueError, match=name):
        _reload_with(monkeypatch, **{name: value})


def test_good_values_are_read(monkeypatch):
    monkeypatch.setenv("CHAT_PASSAGES", "16")
    monkeypatch.setenv("CHAT_MAX_PER_DOCUMENT", "3")
    try:
        importlib.reload(config)
        assert (config.CHAT_PASSAGES, config.CHAT_MAX_PER_DOCUMENT) == (16, 3)
    finally:
        monkeypatch.undo()
        importlib.reload(config)
