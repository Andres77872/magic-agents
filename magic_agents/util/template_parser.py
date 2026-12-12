import hashlib
import json
import re
import time
import urllib.parse
from datetime import datetime, UTC

from jinja2.sandbox import SandboxedEnvironment

# Templates are authored graph data. The sandbox blocks attribute escapes such
# as ``lipsum.__globals__.os.environ`` that would expose server secrets.
env = SandboxedEnvironment()

def regex_replace(s, pattern, repl, ignorecase=False, dotall=False):
    flags = 0
    if ignorecase:
        flags |= re.IGNORECASE
    if dotall:
        flags |= re.DOTALL
    return re.sub(pattern, repl, s, flags=flags)

def regex_findall(s, pattern, ignorecase=False, dotall=False):
    flags = 0
    if ignorecase:
        flags |= re.IGNORECASE
    if dotall:
        flags |= re.DOTALL
    return re.findall(pattern, s, flags=flags)

_NO_FALLBACK = object()


def fromjson(s, fallback=_NO_FALLBACK):
    """Parse a JSON string into a Python object.

    Idempotent: if the input is already a dict, list, or other non-string
    type, it is returned as-is. This handles the case where the parser
    node's safe_json_parse has already converted a JSON string to a dict
    before template rendering.

    Enables Jinja2 templates to decode JSON strings passed as inputs,
    which is essential for parser-to-parser JSON handoff patterns
    (e.g. dynamic flow routing, state management across nodes).

    Text that is not JSON raises, unless a ``fallback`` is given: then it is
    the result (``text | fromjson(none)`` reads a body that may not be JSON).
    """
    # Already-decoded values (dict, list, numbers, booleans, None) pass through,
    # e.g. a parser input "42" that safe_json_parse turned into 42.
    if not isinstance(s, (str, bytes, bytearray)):
        return s
    if fallback is _NO_FALLBACK:
        return json.loads(s)
    try:
        return json.loads(s)
    except ValueError:
        return fallback

def tojson(value, indent=None, sort_keys=False, ensure_ascii=True):
    """Serialize a Python object to a JSON string.

    Enables Jinja2 templates to emit properly-escaped JSON output,
    used by parser nodes that produce JSON for downstream consumption.
    ``sort_keys`` orders object keys; ``ensure_ascii=false`` keeps non-ASCII
    text as it is instead of ``\\u`` escapes (Python's ``json.dumps`` options).
    """
    return json.dumps(value, indent=indent, sort_keys=bool(sort_keys), ensure_ascii=bool(ensure_ascii))

def sha256(value):
    """The SHA-256 hex digest of a text's UTF-8 bytes."""
    return hashlib.sha256(str(value).encode('utf-8')).hexdigest()

def urlsplit(value):
    """The parts of a URL (Python's ``urllib.parse.urlsplit``): ``scheme``,
    ``netloc``, ``hostname`` (lowercase), ``port`` (a number or none), ``path``,
    ``query`` and ``fragment``; none when the text is not a URL that splits
    (for example an unclosed IPv6 bracket or a port that is not a number)."""
    try:
        parts = urllib.parse.urlsplit(str(value))
        port = parts.port
    except ValueError:
        return None
    return {'scheme': parts.scheme, 'netloc': parts.netloc, 'hostname': parts.hostname, 'port': port,
            'path': parts.path, 'query': parts.query, 'fragment': parts.fragment}

def urlquote(value, safe='/'):
    """Percent-encode a text (Python's ``urllib.parse.quote``, UTF-8): every
    character but letters, digits, ``_.-~`` and the ``safe`` ones (default ``/``)."""
    return urllib.parse.quote(str(value), safe=str(safe))

def urlunquote(value):
    """Decode the percent escapes of a text (Python's ``urllib.parse.unquote``,
    UTF-8; an invalid escape stays as it is)."""
    return urllib.parse.unquote(str(value))

def _epoch_ms() -> int:
    """The clock ``now()`` reads: milliseconds since 1970-01-01 UTC."""
    return time.time_ns() // 1_000_000


def now():
    """The current time, read once: ``{"epoch_ms": int, "iso": "2025-12-11T05:48:20.123Z"}``
    (milliseconds since 1970-01-01 UTC, and the same instant in ISO 8601, UTC, milliseconds).

    A durably recorded run keeps the outputs of its finished nodes: a continued
    run sees the times they recorded, never a new reading.
    """
    epoch_ms = _epoch_ms()
    iso = datetime.fromtimestamp(epoch_ms / 1000, UTC).isoformat(timespec='milliseconds')
    return {'epoch_ms': epoch_ms, 'iso': iso.replace('+00:00', 'Z')}

env.filters['regex_replace'] = regex_replace
env.filters['regex_findall'] = regex_findall
env.filters['fromjson'] = fromjson
env.filters['tojson'] = tojson
env.filters['sha256'] = sha256
env.filters['urlsplit'] = urlsplit
env.filters['urlquote'] = urlquote
env.filters['urlunquote'] = urlunquote
# A function every parser template and loop ``until`` may call.
env.globals['now'] = now

def compile_expression(source):
    """A sandboxed Jinja expression (no braces), with the filters above.

    ``compile_expression(source)(**names)`` evaluates it to a Python value (an
    undefined name or attribute gives None). Raises ``TemplateSyntaxError``.
    """
    return env.compile_expression(source)


def template_parse(template, params):
    t = env.from_string(template)  # Use custom env with filters
    o = t.render(params)
    return o