#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""cached_cxx.py CACHE COMPILER ARGUMENTS...   the compiler of a test, through a compiler cache.

ccache does not keep a command that compiles and links at once. Here such a command becomes one that compiles each source and one that links.
Any command of another form goes to the cache as it is. The folder that it runs in is the cache's base, as tests work in a new one each time."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

VALUE = {"-o", "-I", "-isystem", "-include", "-D", "-U", "-x", "-MF", "-MT", "-L", "-l"}
SOURCES = (".cpp", ".cc", ".cu", ".c", ".ii")
LINKED = (".a", ".o", ".so")


def split(args):
    """The arguments to compile with, the sources with their language, and the arguments to link with, where a source is its number. None: not a form that this knows."""
    if {"-c", "-E", "-S", "-fsyntax-only", "-M", "-MM", "-"} & set(args) or any(a.startswith("@") for a in args):
        return None
    compile_, sources, link, language, i = [], [], [], None, 0
    while i < len(args):
        a = args[i]
        both = args[i:i + 2] if a in VALUE else [a]
        i += len(both)
        if a == "-x":
            language = None if both[-1] == "none" else both[-1]
        elif a.startswith("-x"):
            return None
        elif a in ("-o", "-L", "-l") or a.startswith(("-l", "-L", "-Wl,")):
            link += both
        elif a.startswith("-"):
            compile_ += both
            link += both
        elif a.endswith(LINKED) and language is None:
            link.append(a)
        elif a.endswith(SOURCES) and (language or not a.endswith(".cu")):
            link.append(len(sources))
            sources.append((a, language))
        else:
            return None
    return (compile_, sources, link) if sources and "-o" in args else None


def main(cache, compiler, *args):
    env = dict(os.environ, CCACHE_BASEDIR=os.getcwd())
    parts = split(args)
    if parts is None:
        os.execvpe(cache, [cache, compiler, *args], env)
    compile_, sources, link = parts
    with tempfile.TemporaryDirectory(prefix="objects-", dir=".") as folder:
        objects = [f"{Path(folder).name}/{n}.o" for n in range(len(sources))]
        for (source, language), out in zip(sources, objects):
            code = subprocess.run([cache, compiler, *compile_, *(["-x", language] if language else []), "-c", source, "-o", out], env=env).returncode
            if code:
                return code
        return subprocess.run([compiler, *(objects[a] if isinstance(a, int) else a for a in link)]).returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
