import os
from email.header import Header

import pytest

from evalium.failure_paths import exception_fields


def encoding_failure(value, *, header=True):
    with pytest.raises(UnicodeEncodeError) as failed:
        if header:
            Header(value, "iso-8859-1").encode()
        else:
            value.encode("latin-1")
    return exception_fields(failed.value)


def test_mail_id_position_is_relative_to_the_unchanged_domain():
    short = encoding_failure(f"<170000000000.{os.getpid()}.12345@漢字>")
    long = encoding_failure(f"<170000000001.{os.getpid()}.1234567@漢字>")
    assert short["failure_fingerprint"] == long["failure_fingerprint"]
    assert short["exact_message_sha256"] != long["exact_message_sha256"]
    for domain in ("a漢字", "漢語", "漢字.net"):
        other = encoding_failure(f"<170000000000.{os.getpid()}.12345@{domain}>")
        assert short["failure_fingerprint"] != other["failure_fingerprint"]


def test_non_header_positions_and_literal_prefixes_remain_distinct():
    for a, b in [("a漢字", "ab漢字"), ("<fixed@漢字>", "<fixed2@漢字>")]:
        assert encoding_failure(a)["failure_fingerprint"] != encoding_failure(b)["failure_fingerprint"]
    assert "fingerprint_scope" not in encoding_failure(f"<170000000000.{os.getpid()}.12345@漢字>", header=False)
