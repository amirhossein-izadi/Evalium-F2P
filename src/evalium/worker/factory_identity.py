"""Evidence for identity assertions comparing a local factory and its product."""

from inspect import CO_NESTED, CO_VARARGS, CO_VARKEYWORDS, getattr_static
from types import CodeType, FunctionType
from weakref import ref


def _simple(code, args):
    return (code.co_argcount == args and not code.co_kwonlyargcount
            and not code.co_flags & (CO_VARARGS | CO_VARKEYWORDS))


def factory_codes(test):
    """Limit profiling to local nullary functions and local callable instances."""
    for child in test.co_consts:
        if type(child) is not CodeType:
            continue
        if child.co_name.isidentifier() and child.co_flags & CO_NESTED and _simple(child, 0):
            yield id(child)
        for method in child.co_consts:
            if type(method) is CodeType and method.co_name == "__call__" and _simple(method, 1):
                yield id(method)


def record_return(frame, value):
    """Remember the actual objects without retaining them or invoking user code."""
    caller = frame.f_back
    code = frame.f_code
    if caller is None:
        return False
    try:
        receiver = ref(frame.f_locals.get(code.co_varnames[0])) if code.co_argcount else None
        return (ref(value), receiver, frame.f_lasti, caller.f_code.co_filename,
                caller.f_code.co_firstlineno, caller.f_lasti)
    except TypeError:
        return False


def _plain(cls):
    return (type(cls) is type and getattr_static(cls, "__repr__") is object.__repr__
            and type(cls.__module__) is str and type(cls.__qualname__) is str)


def _key(factory, value, caller, records, reverse):
    cls = type(value)
    if not _plain(cls):
        return None
    direct = type(factory) is FunctionType
    if direct:
        fn = factory
    elif _plain(type(factory)):
        fn = vars(type(factory)).get("__call__")
    else:
        return None
    if (type(fn) is not FunctionType or type(fn.__module__) is not str or type(fn.__name__) is not str
            or type(fn.__qualname__) is not str or fn.__name__ != fn.__code__.co_name):
        return None
    entry = records.get(id(fn.__code__))
    if not entry or entry[0]() is not value:
        return None
    aliases = sorted(k for k, v in caller.f_locals.items() if v is value and type(k) is str)
    identity = (reverse, fn.__module__, fn.__qualname__, fn.__code__.co_filename,
                fn.__code__.co_firstlineno, cls.__module__, cls.__qualname__, entry[2:], aliases)
    if direct:
        if entry[1] is None and caller.f_locals.get(fn.__name__) is fn:
            return identity
    elif entry[1] is not None and entry[1]() is factory:
        bindings = sorted(k for k, v in caller.f_locals.items() if v is factory and type(k) is str)
        if bindings:
            return identity, type(factory).__module__, type(factory).__qualname__, bindings


def match_factory(values, caller, records):
    """Require exactly one proven direction and an intact default diagnostic."""
    left, right = values["expr1"], values["expr2"]
    forward = _key(right, left, caller, records, False)
    reverse = _key(left, right, caller, records, True)
    if (forward is None) == (reverse is None):
        return None
    # _key verified plain object repr or builtin function repr for each operand.
    if values["standardMsg"] == "%r is not %r" % (left, right):
        return forward or reverse
