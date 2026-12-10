"""Supply minimal Django defaults when a standalone test has no settings of its own."""

import ast
import os


def _configures_settings(source):
    tree = ast.parse(source)
    settings_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "django.conf"
        for alias in node.names
        if alias.name == "settings"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "configure":
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and receiver.id in settings_names:
                return True
            if isinstance(receiver, ast.Attribute) and receiver.attr == "settings":
                return True
        # A candidate can point Django at its own settings module before setup.
        if isinstance(node, ast.Constant) and node.value == "DJANGO_SETTINGS_MODULE":
            return True
    return False


def configure_candidate(source):
    if "django" not in source or _configures_settings(source):
        return
    try:
        import django
        from django.conf import settings
    except ImportError:
        return
    if settings.configured or os.environ.get("DJANGO_SETTINGS_MODULE"):
        return
    settings.configure(
        DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}},
        INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth"],
        LANGUAGE_CODE="en-us", USE_I18N=True, SECRET_KEY="evalium-screening",
    )
    django.setup()
