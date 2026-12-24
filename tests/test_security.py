"""Unit tests of the web hardening helpers."""

import base64
import hashlib

import pytest

from superconductor_tc.security import content_security_policy


def test_policy_pins_the_exact_inline_blocks():
    page = "<style>p{}</style><script>run()</script>"
    policy = content_security_policy(page)
    expected = base64.b64encode(hashlib.sha256(b"run()").digest()).decode()
    assert f"script-src 'sha256-{expected}'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy


def test_a_changed_script_gets_a_different_hash():
    before = content_security_policy("<style></style><script>a()</script>")
    after = content_security_policy("<style></style><script>b()</script>")
    assert before != after


def test_page_without_inline_blocks_is_an_error():
    with pytest.raises(ValueError):
        content_security_policy("<p>no script</p>")
