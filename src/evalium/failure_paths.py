"""Canonicalize Python tempfile directory names in repeated failure evidence."""

import re

# Assertion messages can include either actual ANSI color or its repr.
_TEMP_DIRECTORY = re.compile(
    r"((?:\x1b|\\x1b)\[[0-9;]*m|(?<![\w/.-]))/tmp/tmp[a-z0-9_]{8}(?=/)", re.ASCII,
)


def normalize_temp_paths(message):
    return _TEMP_DIRECTORY.sub(r"\g<1>/tmp/<tempdir>", message)
