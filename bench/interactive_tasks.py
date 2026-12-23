"""The ten tasks of bench/interactive_eval.py: small changes to real repositories in three prompts.

All repositories are pinned to a commit and need only Python's standard library. The first prompt
takes a number from a screenshot, the second changes a requirement of the first, and the last one
asks for error handling and a release note, whose format only a skill describes.

`check` runs after the last prompt, with `NUMBER` from the screenshot. It is never shown to the
agent. `solution` has the code that each prompt could lead to, appended to the module. Only the mock
model uses it, which also proves that the checks can be passed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    url: str
    commit: str
    module: str  # the file that gets the new function
    function: str
    number: int  # what screen.png shows for the first prompt
    prompts: tuple[str, str, str]  # one line each: barehand reads a prompt per line from a pipe
    solution: tuple[str, str, str]
    check: str

    @property
    def source(self) -> str:
        """The folder that goes on the import path."""
        return "src" if self.module.startswith("src/") else "."


NOTE = " Finally, write the release note for the new function as the release-note skill says."

TASKS = [
    Task(
        "boltons", "https://github.com/mahmoud/boltons", "d31d821d56c8f7756af9c30a864077f2e5855321",
        "boltons/strutils.py", "truncate_middle", 37,
        ("Add a function truncate_middle(text, width) to boltons/strutils.py and to its __all__. It returns the text "
         "unchanged if it has at most width characters. Otherwise it replaces the middle with '...', so that the "
         "result has exactly width characters. If the kept characters cannot be split evenly, the left side gets one "
         "more. The default of width is the number shown in the screenshot screen.png, so look at that image first.",
         "I tried your function, and the marker should not be fixed. Add a keyword argument marker, '...' by default. "
         "If width is smaller than the length of the marker, return the first width characters of the marker.",
         "Now make it robust: a negative width raises ValueError, and a text that is not a str raises TypeError." + NOTE),
        ('''
__all__.append('truncate_middle')


def truncate_middle(text, width=NUMBER):
    if len(text) <= width:
        return text
    kept = width - 3
    right = kept // 2
    return text[:kept - right] + '...' + text[len(text) - right:]
''', '''
def truncate_middle(text, width=NUMBER, marker='...'):
    if len(text) <= width:
        return text
    kept = width - len(marker)
    if kept < 0:
        return marker[:width]
    right = kept // 2
    return text[:kept - right] + marker + text[len(text) - right:]
''', '''
_truncate_middle = truncate_middle


def truncate_middle(text, width=NUMBER, marker='...'):
    if not isinstance(text, str):
        raise TypeError('text must be a str')
    if width < 0:
        raise ValueError('width must not be negative')
    return _truncate_middle(text, width, marker)
'''),
        '''
from boltons import strutils
f = strutils.truncate_middle
assert "truncate_middle" in strutils.__all__
assert f("x" * NUMBER) == "x" * NUMBER and len(f("x" * (NUMBER + 1))) == NUMBER
assert f("abcdefghij", 8) == "abc...ij" and f("abcdefghij", 7) == "ab...ij" and f("abc", 3) == "abc"
assert f("abcdefghij", 6, marker="~") == "abc~ij" and f("abcdefghij", 2) == ".." and f("abcdefghij", 3) == "..."
assert f("abcdefghij", 4) == "a..." and f("abc", 0) == ""
raises(ValueError, f, "abc", -1)
raises(TypeError, f, b"abc", 10)
'''),
    Task(
        "tabulate", "https://github.com/astanin/python-tabulate", "268615a5c27dc40e5c22454c07b44d5c50410da0",
        "tabulate/__init__.py", "transpose_rows", 24,
        ("Add a function transpose_rows(rows, limit) to tabulate/__init__.py. It takes a list of rows and returns the "
         "transposed table as a list of lists. Rows can have different lengths: missing cells become ''. Only the "
         "first limit rows are used. The default of limit is the number shown in the screenshot screen.png, so look at "
         "that image first.",
         "That works, but I also need the column names. Add a keyword argument headers, None by default. If it is given, "
         "each row of the result starts with the header of that column, and '' where there are fewer headers than "
         "columns. If there are more headers than columns, the others get rows too, filled with ''.",
         "Now make it robust: rows can be any iterable, also a generator, of which no more than limit rows are "
         "consumed, and a negative limit raises ValueError." + NOTE),
        ('''

def transpose_rows(rows, limit=NUMBER):
    rows = [list(r) for r in rows[:limit]]
    width = max(map(len, rows), default=0)
    return [[r[i] if i < len(r) else "" for r in rows] for i in range(width)]
''', '''

def transpose_rows(rows, limit=NUMBER, headers=None):
    rows = [list(r) for r in rows[:limit]]
    if headers is not None:
        rows.insert(0, list(headers))
    width = max(map(len, rows), default=0)
    return [[r[i] if i < len(r) else "" for r in rows] for i in range(width)]
''', '''

_transpose_rows = transpose_rows


def transpose_rows(rows, limit=NUMBER, headers=None):
    from itertools import islice

    if limit < 0:
        raise ValueError("limit must not be negative")
    return _transpose_rows(list(islice(rows, limit)), limit, headers)
'''),
        '''
from tabulate import tabulate, transpose_rows as f
assert f([[1, 2, 3], [4]]) == [[1, 4], [2, ""], [3, ""]] and f([]) == []
assert len(f([[0]] * (NUMBER + 5))[0]) == NUMBER
assert f([[1, 2], [3, 4]], headers=["a"]) == [["a", 1, 3], ["", 2, 4]]
assert f([[1]], headers=["a", "b"]) == [["a", 1], ["b", ""]] and f([[1], [2]], 1) == [[1]]
rows = iter([[1], [2], [3]])
assert f(rows, 2) == [[1, 2]] and next(rows) == [3]
raises(ValueError, f, [[1]], -1)
assert tabulate([[1, 2]], tablefmt="plain") == "1  2"
'''),
    Task(
        "schedule", "https://github.com/dbader/schedule", "82a43db1b938d8fdf60103bd41f329e06c8d3651",
        "schedule/__init__.py", "upcoming", 90,
        ("Add a method upcoming(within) to the class Scheduler in schedule/__init__.py. It returns a list of the jobs "
         "whose next run is at most within seconds from now, overdue ones included, sorted by next run. The default of "
         "within is the number shown in the screenshot screen.png, so look at that image first.",
         "Good. I also want to use it like the other shortcuts: add a module-level function upcoming for the default "
         "scheduler. And both should take a second argument tag, None by default, that keeps only jobs with that tag.",
         "Now make it robust: a negative within raises ScheduleValueError, and jobs without a next run are left out "
         "instead of failing." + NOTE),
        ('''

def _upcoming(self, within=NUMBER):
    end = datetime.datetime.now() + datetime.timedelta(seconds=within)
    return sorted(job for job in self.jobs if job.next_run <= end)


Scheduler.upcoming = _upcoming
''', '''

def _upcoming(self, within=NUMBER, tag=None):
    end = datetime.datetime.now() + datetime.timedelta(seconds=within)
    return sorted(job for job in self.get_jobs(tag) if job.next_run <= end)


def upcoming(within=NUMBER, tag=None):
    return default_scheduler.upcoming(within, tag)


Scheduler.upcoming = _upcoming
''', '''

def _upcoming(self, within=NUMBER, tag=None):
    if within < 0:
        raise ScheduleValueError("within must not be negative")
    end = datetime.datetime.now() + datetime.timedelta(seconds=within)
    return sorted(job for job in self.get_jobs(tag) if job.next_run is not None and job.next_run <= end)


Scheduler.upcoming = _upcoming
'''),
        '''
import schedule
s = schedule.Scheduler()
late = s.every(NUMBER + 30).seconds.do(print).tag("a")
second = s.every(NUMBER - 10).seconds.do(print).tag("a")
first = s.every(5).seconds.do(print).tag("b")
assert s.upcoming() == [first, second] and s.upcoming(NUMBER + 60) == [first, second, late]
assert s.upcoming(NUMBER, "a") == [second] and s.upcoming(tag="none") == [] and s.upcoming(0) == []
first.next_run = None
assert s.upcoming() == [second]
raises(schedule.ScheduleValueError, s.upcoming, -1)
job = schedule.every(3).seconds.do(print).tag("x")
assert schedule.upcoming() == [job] and schedule.upcoming(10, tag="y") == []
'''),
    Task(
        "toolz", "https://github.com/pytoolz/toolz", "451af60dec590a6010e2babdbf391ea8f815122f",
        "toolz/dicttoolz.py", "flatten_keys", 4,
        ("Add a function flatten_keys(d, max_depth) to toolz/dicttoolz.py and to its __all__. It turns a nested dict "
         "into a flat one, with the keys of the levels joined by '.': {'a': {'b': 1}} becomes {'a.b': 1}. A key of the "
         "result joins at most max_depth levels, and deeper dicts stay as values. The default of max_depth is the "
         "number shown in the screenshot screen.png, so look at that image first.",
         "Two changes. The separator should be a keyword argument sep, '.' by default. And an empty dict inside must "
         "not disappear: keep it as a value.",
         "Now make it robust: keys that are not strings are converted with str, two values that end up with the same "
         "key raise ValueError, and so does a max_depth below 1. The input must not be modified." + NOTE),
        ('''

__all__ += ('flatten_keys',)


def flatten_keys(d, max_depth=NUMBER):
    result = {}
    for key, value in d.items():
        if isinstance(value, dict) and max_depth > 1:
            for rest, inner in flatten_keys(value, max_depth - 1).items():
                result[key + '.' + rest] = inner
        else:
            result[key] = value
    return result
''', '''

def flatten_keys(d, max_depth=NUMBER, sep='.'):
    result = {}
    for key, value in d.items():
        if isinstance(value, dict) and value and max_depth > 1:
            for rest, inner in flatten_keys(value, max_depth - 1, sep).items():
                result[key + sep + rest] = inner
        else:
            result[key] = value
    return result
''', '''

def flatten_keys(d, max_depth=NUMBER, sep='.'):
    if max_depth < 1:
        raise ValueError('max_depth must be at least 1')
    result = {}
    for key, value in d.items():
        if isinstance(value, dict) and value and max_depth > 1:
            items = [(str(key) + sep + rest, inner)
                     for rest, inner in flatten_keys(value, max_depth - 1, sep).items()]
        else:
            items = [(str(key), value)]
        for name, inner in items:
            if name in result:
                raise ValueError('more than one value for ' + name)
            result[name] = inner
    return result
'''),
        '''
import toolz
from toolz import dicttoolz
f = toolz.flatten_keys
assert "flatten_keys" in dicttoolz.__all__ and f({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
deep = {"x": 0}
for _ in range(NUMBER):
    deep = {"k": deep}
assert f(deep) == {".".join(["k"] * NUMBER): {"x": 0}}
assert f({"a": {"b": {"c": 1}}}, 2, sep="/") == {"a/b": {"c": 1}} and f({"a": {"b": 1}}, 1) == {"a": {"b": 1}}
assert f({"a": {}, "b": {"c": {}}}) == {"a": {}, "b.c": {}} and f({1: {2: 3}}) == {"1.2": 3} and f({}) == {}
raises(ValueError, f, {"a": {"b": 1}, "a.b": 2})
raises(ValueError, f, {"a": 1}, 0)
assert toolz.merge({1: 1}, {2: 2}) == {1: 1, 2: 2}
'''),
    Task(
        "inflection", "https://github.com/jpvanhal/inflection", "1d1699df2a988bc3038326d1663ee2510df33a69",
        "inflection/__init__.py", "acronym", 6,
        ("Add a function acronym(phrase, max_length) to inflection/__init__.py. It returns the first letters of the "
         "words in upper case: 'portable network graphics' becomes 'PNG'. Words are separated by whitespace, hyphens, "
         "and underscores. The result is cut to max_length characters. The default of max_length is the number shown in "
         "the screenshot screen.png, so look at that image first.",
         "Small words should not count. Add a keyword argument ignore, ('and', 'of', 'the') by default, with words to "
         "skip, compared without regard to case. If that would skip every word, skip none.",
         "Now make it robust: a word that consists of digits is kept whole, so 'model 100' becomes 'M100', and a "
         "max_length below 1 raises ValueError." + NOTE),
        ('''

def acronym(phrase, max_length=NUMBER):
    words = re.split(r"[\\s_-]+", phrase.strip(" -_"))
    return "".join(w[:1] for w in words).upper()[:max_length]
''', '''

def acronym(phrase, max_length=NUMBER, ignore=("and", "of", "the")):
    words = [w for w in re.split(r"[\\s_-]+", phrase) if w]
    skipped = {w.lower() for w in ignore}
    words = [w for w in words if w.lower() not in skipped] or words
    return "".join(w[0] for w in words).upper()[:max_length]
''', '''

def acronym(phrase, max_length=NUMBER, ignore=("and", "of", "the")):
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    words = [w for w in re.split(r"[\\s_-]+", phrase) if w]
    skipped = {w.lower() for w in ignore}
    words = [w for w in words if w.lower() not in skipped] or words
    return "".join(w if w.isdigit() else w[0] for w in words).upper()[:max_length]
'''),
        '''
import inflection
f = inflection.acronym
assert f("portable network graphics") == "PNG" and f("read-only_memory unit") == "ROMU"
assert f(" ".join("abcdefghijklmnop")) == "ABCDEFGHIJKLMNOP"[:NUMBER] and f("a b c", 2) == "AB"
assert f("Department of the Interior and Parks") == "DIP" and f("of the") == "OT" and f("") == ""
assert f("one two three", ignore=["TWO"]) == "OT" and f("model 100") == "M100" and f("a 2024 plan", 3) == "A20"
raises(ValueError, f, "a", 0)
assert inflection.pluralize("post") == "posts"
'''),
    Task(
        "itsdangerous", "https://github.com/pallets/itsdangerous", "672971d66a2ef9f85151e53283113f33d642dabd",
        "src/itsdangerous/encoding.py", "group_token", 12,
        ("Add a function group_token(token, size) to src/itsdangerous/encoding.py, to make tokens easier to read aloud. "
         "It takes a str or bytes and returns a str in which a space follows every size characters, but not the last "
         "one. The default of size is the number shown in the screenshot screen.png, so look at that image first.",
         "I also need the way back. Add ungroup_token(text), which takes a str or bytes and returns the token as bytes, "
         "like the other functions here. And let both take a keyword argument sep, ' ' by default.",
         "Now make it robust: in both functions, a sep that is empty or has a character of the URL-safe base64 alphabet, "
         "a '=', or a '.' raises ValueError, because the token could not be restored. So does a size below 1. Export both "
         "functions from the package, as it does with base64_encode. Finally, write one release note, for group_token, "
         "as the release-note skill says."),
        ('''

def group_token(token: str | bytes, size: int = NUMBER) -> str:
    text = want_bytes(token).decode()
    return " ".join(text[i : i + size] for i in range(0, len(text), size))
''', '''

def group_token(token: str | bytes, size: int = NUMBER, *, sep: str = " ") -> str:
    text = want_bytes(token).decode()
    return sep.join(text[i : i + size] for i in range(0, len(text), size))


def ungroup_token(text: str | bytes, *, sep: str = " ") -> bytes:
    return want_bytes(text).replace(want_bytes(sep), b"")
''', '''

def _check_sep(sep: str) -> None:
    if not sep or any(c in _base64_alphabet + b"." for c in sep.encode()):
        raise ValueError("sep must not be empty or part of a token")


def group_token(token: str | bytes, size: int = NUMBER, *, sep: str = " ") -> str:
    _check_sep(sep)
    if size < 1:
        raise ValueError("size must be at least 1")
    text = want_bytes(token).decode()
    return sep.join(text[i : i + size] for i in range(0, len(text), size))


def ungroup_token(text: str | bytes, *, sep: str = " ") -> bytes:
    _check_sep(sep)
    return want_bytes(text).replace(want_bytes(sep), b"")


import itsdangerous  # noqa: E402

itsdangerous.group_token, itsdangerous.ungroup_token = group_token, ungroup_token
'''),
        '''
import itsdangerous
f, g = itsdangerous.group_token, itsdangerous.ungroup_token
assert f("abcdefg", 3) == "abc def g" and f(b"abcdef", 3) == "abc def" and f("") == ""
assert f("x" * (NUMBER + 1)) == "x" * NUMBER + " x" and f("abcd", 2, sep="/") == "ab/cd"
assert g("abc def g") == b"abcdefg" and g(b"ab/cd", sep="/") == b"abcd"
token = itsdangerous.URLSafeSerializer("key").dumps([1, 2, 3])
assert itsdangerous.URLSafeSerializer("key").loads(g(f(token))) == [1, 2, 3]
for sep in ("", "-", "_", "=", ".", "/a"):
    raises(ValueError, f, "abc", 2, sep=sep)
    raises(ValueError, g, "abc", sep=sep)
raises(ValueError, f, "abc", 0)
'''),
    Task(
        "semver", "https://github.com/python-semver/python-semver", "4b634fa144f4d2d065cf00ba723958a1c045de22",
        "src/semver/version.py", "next_releases", 5,
        ("Add a method next_releases(count) to the class Version in src/semver/version.py. It returns a list of the next "
         "count patch releases: for 1.2.3 and a count of 2, the versions 1.2.4 and 1.2.5. The default of count is the "
         "number shown in the screenshot screen.png, so look at that image first.",
         "Patch releases are not enough. Add a second argument part, 'patch' by default, that can also be 'minor' or "
         "'major': for 1.2.3, two minor releases are 1.3.0 and 1.4.0.",
         "Now make it robust: a negative count and an unknown part raise ValueError, also if count is 0. And calling it "
         "on a subclass of Version returns objects of that subclass." + NOTE),
        ('''

def _next_releases(self, count=NUMBER):
    releases = [self]
    for _ in range(count):
        releases.append(releases[-1].bump_patch())
    return releases[1:]


Version.next_releases = _next_releases
''', '''

def _next_releases(self, count=NUMBER, part="patch"):
    releases = [self]
    for _ in range(count):
        releases.append(getattr(releases[-1], "bump_" + part)())
    return releases[1:]


Version.next_releases = _next_releases
''', '''

_unchecked_next_releases = _next_releases


def _next_releases(self, count=NUMBER, part="patch"):
    if count < 0:
        raise ValueError("count must not be negative")
    if part not in ("major", "minor", "patch"):
        raise ValueError("part must be major, minor, or patch")
    return _unchecked_next_releases(self, count, part)


Version.next_releases = _next_releases
'''),
        '''
from semver import Version
v = Version.parse("1.2.3")
def f(*args, **kwargs):
    return [str(x) for x in v.next_releases(*args, **kwargs)]
assert f(2) == ["1.2.4", "1.2.5"] and len(f()) == NUMBER and f(0) == [] and str(v) == "1.2.3"
assert f(2, "minor") == ["1.3.0", "1.4.0"] and f(2, part="major") == ["2.0.0", "3.0.0"]
raises(ValueError, v.next_releases, -1)
raises(ValueError, v.next_releases, 1, "build")
raises(ValueError, v.next_releases, 0, "prerelease")
class Sub(Version):
    pass
assert all(type(x) is Sub for x in Sub(1, 2, 3).next_releases(2, "minor"))
'''),
    Task(
        "parse", "https://github.com/r1chardj0n3s/parse", "f2cddeb909f09fae7b9c5680339fee648a87b2ef",
        "parse/__init__.py", "parse_lines", 15,
        ("Add a function parse_lines(format, lines, limit) to parse/__init__.py. It parses each string of the list "
         "lines with the format and returns the list of results, without the lines that do not match. It stops after "
         "limit results. The default of limit is the number shown in the screenshot screen.png, so look at that image "
         "first.",
         "Skipping bad lines silently is not always right. Add a keyword argument on_mismatch: 'skip' is the default and "
         "does what you have now, 'none' puts a None in the result, which counts towards limit, and 'raise' raises "
         "ValueError with the 1-based number of the line in its message.",
         "Now make it robust: lines can also be one str, which is split into its lines, and any other value of "
         "on_mismatch raises ValueError, even without any lines." + NOTE),
        ('''

def parse_lines(format, lines, limit=NUMBER):
    parser = Parser(format)
    results = [r for r in map(parser.parse, lines) if r is not None]
    return results[:limit]
''', '''

def parse_lines(format, lines, limit=NUMBER, on_mismatch="skip"):
    parser = Parser(format)
    results = []
    for number, line in enumerate(lines, 1):
        if len(results) >= limit:
            break
        result = parser.parse(line)
        if result is None and on_mismatch == "raise":
            raise ValueError("line %d does not match" % number)
        if result is not None or on_mismatch == "none":
            results.append(result)
    return results
''', '''

_parse_lines = parse_lines


def parse_lines(format, lines, limit=NUMBER, on_mismatch="skip"):
    if on_mismatch not in ("skip", "none", "raise"):
        raise ValueError("on_mismatch must be skip, none, or raise")
    return _parse_lines(format, lines.splitlines() if isinstance(lines, str) else lines, limit, on_mismatch)
'''),
        '''
import parse
f = parse.parse_lines
def values(*args, **kwargs):
    return [r and r["n"] for r in f("n={n:d}", *args, **kwargs)]
assert values(["n=1", "x", "n=3"]) == [1, 3] and values(["n=%d" % i for i in range(99)]) == list(range(NUMBER))
assert values(["x", "n=1", "n=2"], 1) == [1] and values(["x", "n=1", "n=2"], 2, on_mismatch="none") == [None, 1]
try:
    values(["n=1", "n=2", "oops"], on_mismatch="raise")
except ValueError as e:
    assert "3" in str(e)
else:
    raise AssertionError("no error for a mismatch")
assert values(["n=1", "oops"], 1, on_mismatch="raise") == [1] and values("n=1\\nn=2\\n") == [1, 2]
raises(ValueError, f, "n={n:d}", [], on_mismatch="ignore")
'''),
    Task(
        "mistune", "https://github.com/lepture/mistune", "f7ec702edfc1ad5579a76f881238841af266d93c",
        "src/mistune/util.py", "excerpt", 60,
        ("Add a function excerpt(html, length) to src/mistune/util.py. It removes the tags with striptags, turns each run "
         "of whitespace into one space, and strips the ends. If the text has more than length characters, it is cut "
         "after the last whole word that leaves room for a final '…', so that the result has at most length characters, "
         "with no space before the '…'. The default of length is the number shown in the screenshot screen.png, so look "
         "at that image first.",
         "Two changes. The '…' should be a keyword argument suffix. And if not even the first word fits, cut inside that "
         "word, so that the result has exactly length characters.",
         "Now make it robust: entities such as &amp; are unescaped after the tags are removed and before the length is "
         "measured, and a length smaller than that of the suffix raises ValueError, even for a short text." + NOTE),
        ('''

def excerpt(html: str, length: int = NUMBER) -> str:
    text = " ".join(striptags(html).split())
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + "…"
''', '''

def _shorten(text: str, length: int, suffix: str) -> str:
    text = " ".join(text.split())
    if len(text) <= length:
        return text
    room = length - len(suffix)
    cut = text[:room]
    if text[room] != " " and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + suffix


def excerpt(html: str, length: int = NUMBER, *, suffix: str = "…") -> str:
    return _shorten(striptags(html), length, suffix)
''', '''

def excerpt(html: str, length: int = NUMBER, *, suffix: str = "…") -> str:
    if length < len(suffix):
        raise ValueError("length must have room for the suffix")
    return _shorten(unescape(striptags(html)), length, suffix)
'''),
        '''
import mistune
from mistune.util import excerpt as f
assert f("<p>Hello  <b>big</b>\\n world </p>") == "Hello big world" and f("") == ""
assert f("one two three", 9) == "one two…" and f("one two three", 8) == "one two…" and f("one two three", 7) == "one…"
assert f("x" * NUMBER) == "x" * NUMBER and len(f("x" * (NUMBER + 1))) == NUMBER
assert f("one two three", 11, suffix=" [more]") == "one [more]" and f("abcdefgh", 5) == "abcd…"
assert f("a &amp; b", 5) == "a & b" and f("&lt;b&gt; text") == "<b> text"
raises(ValueError, f, "a", 2, suffix="...")
assert mistune.html("*a*") == "<p><em>a</em></p>\\n"
'''),
    Task(
        "packaging", "https://github.com/pypa/packaging", "51b50e70b51e377dd3f3de6eb32abffb73918c67",
        "src/packaging/version.py", "newest", 3,
        ("Add a function newest(versions, count) to src/packaging/version.py and to its __all__. It takes an iterable of "
         "strings and Version objects and returns a list of the count highest ones as Version objects, the highest "
         "first, without duplicates: '1.0' and '1.0.0' are the same version. The default of count is the number shown in "
         "the screenshot screen.png, so look at that image first.",
         "I need to leave out unstable versions. Add a keyword argument prereleases, True by default. With False, "
         "pre-releases and development releases are left out, before the count highest are taken.",
         "Now make it robust: strings that are not valid versions are skipped, unless a new keyword argument strict is "
         "True, which raises InvalidVersion for them. It is False by default. A negative count raises ValueError." + NOTE),
        ('''

__all__ += ["newest"]


def newest(versions, count=NUMBER):
    parsed = {v if isinstance(v, Version) else Version(v) for v in versions}
    return sorted(parsed, reverse=True)[:count]
''', '''

def newest(versions, count=NUMBER, *, prereleases=True):
    parsed = {v if isinstance(v, Version) else Version(v) for v in versions}
    return sorted((v for v in parsed if prereleases or not v.is_prerelease), reverse=True)[:count]
''', '''

_newest = newest


def newest(versions, count=NUMBER, *, prereleases=True, strict=False):
    if count < 0:
        raise ValueError("count must not be negative")
    parsed = []
    for version in versions:
        try:
            parsed.append(version if isinstance(version, Version) else Version(version))
        except InvalidVersion:
            if strict:
                raise
    return _newest(parsed, count, prereleases=prereleases)
'''),
        '''
from packaging import version
from packaging.version import InvalidVersion, Version
def f(*args, **kwargs):
    found = version.newest(*args, **kwargs)
    assert all(isinstance(v, Version) for v in found)
    return [str(v) for v in found]
assert "newest" in version.__all__ and f(["1.0", "1.10", Version("1.9")], 2) == ["1.10", "1.9"]
assert len(f([str(i) for i in range(NUMBER + 4)])) == NUMBER and len(f(["1.0", "1.0.0", Version("1")])) == 1
unstable = ["1.0", "2.0rc1", "2.0.dev3", "1.5.post1"]
assert f(iter(unstable), 1) == ["2.0rc1"] and f(unstable, 2, prereleases=False) == ["1.5.post1", "1.0"]
assert f(["1.0", "oops", ""]) == ["1.0"] and f(["1.0"], 0) == []
raises(InvalidVersion, version.newest, ["1.0", "oops"], strict=True)
raises(ValueError, version.newest, ["1.0"], -1)
'''),
]
