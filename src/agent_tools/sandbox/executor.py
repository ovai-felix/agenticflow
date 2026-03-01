"""Sandboxed code execution via subprocess with import blocking."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import textwrap
from dataclasses import dataclass, field
from typing import Any

ALLOWED_MODULES = frozenset(
    {
        "math",
        "statistics",
        "datetime",
        "time",
        "json",
        "csv",
        "re",
        "string",
        "collections",
        "itertools",
        "functools",
        "operator",
        "decimal",
        "fractions",
        "random",
        "textwrap",
        "unicodedata",
        "enum",
        "copy",
        "pprint",
        "dataclasses",
        "typing",
        "abc",
        "numbers",
        "cmath",
        "pandas",
        "matplotlib",
        "matplotlib.pyplot",
        "numpy",
    }
)

BLOCKED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "requests",
        "httpx",
        "urllib",
        "http",
        "importlib",
        "ctypes",
        "pickle",
        "shelve",
        "signal",
        "threading",
        "multiprocessing",
        "asyncio",
        "pathlib",
        "glob",
        "tempfile",
        "webbrowser",
        "code",
        "codeop",
        "compile",
        "compileall",
    }
)


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    return_value: Any = None
    files_created: list[str] = field(default_factory=list)
    timed_out: bool = False
    error: str | None = None


_RUNNER_TEMPLATE = textwrap.dedent("""\
    import builtins
    import json
    import os as _os
    import sys

    _output_dir = {output_dir!r}

    ALLOWED = {allowed!r}
    BLOCKED = {blocked!r}

    _original_import = builtins.__import__

    def _guarded_import(name, *args, **kwargs):
        top_level = name.split(".")[0]
        if top_level in BLOCKED:
            raise ImportError(f"Import of '{{name}}' is not allowed in sandbox")
        if top_level not in ALLOWED and name not in ALLOWED:
            raise ImportError(f"Import of '{{name}}' is not allowed in sandbox")
        return _original_import(name, *args, **kwargs)

    builtins.__import__ = _guarded_import

    # Redirect matplotlib to file output
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        pass

    _result = {{"return_value": None, "files_created": []}}

    try:
        exec(open({code_path!r}).read())
    except Exception as e:
        print(f"{{type(e).__name__}}: {{e}}", file=sys.stderr)
        sys.exit(1)

    # Check for files created in output dir
    if _os.path.isdir(_output_dir):
        for f in _os.listdir(_output_dir):
            _result["files_created"].append(_os.path.join(_output_dir, f))

    print("__SANDBOX_RESULT__" + json.dumps(_result))
""")


class SandboxExecutor:
    def __init__(
        self,
        output_dir: str | None = None,
        timeout: float = 10.0,
        max_memory_mb: int = 256,
    ) -> None:
        self.output_dir = output_dir or tempfile.mkdtemp(prefix="agent_sandbox_")
        self.timeout = timeout
        self.max_memory_mb = max_memory_mb
        os.makedirs(self.output_dir, exist_ok=True)

    async def execute(self, code: str) -> SandboxResult:
        # Write user code to a temp file
        code_file = os.path.join(self.output_dir, "_user_code.py")
        with open(code_file, "w") as f:
            f.write(code)

        # Write runner script
        runner_code = _RUNNER_TEMPLATE.format(
            allowed=set(ALLOWED_MODULES),
            blocked=set(BLOCKED_MODULES),
            output_dir=self.output_dir,
            code_path=code_file,
        )
        runner_file = os.path.join(self.output_dir, "_runner.py")
        with open(runner_file, "w") as f:
            f.write(runner_code)

        try:
            proc = await asyncio.create_subprocess_exec(
                "python3",
                runner_file,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.output_dir,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout
            )
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            return SandboxResult(
                stdout="",
                stderr="",
                timed_out=True,
                error="Code execution timed out",
            )
        except Exception as exc:
            return SandboxResult(
                stdout="",
                stderr="",
                error=f"Sandbox execution failed: {exc}",
            )
        finally:
            # Cleanup temp files
            for f in (code_file, runner_file):
                if os.path.exists(f):
                    os.remove(f)

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")

        # Parse result
        return_value = None
        files_created: list[str] = []
        marker = "__SANDBOX_RESULT__"
        if marker in stdout:
            parts = stdout.split(marker, 1)
            stdout = parts[0]
            try:
                result_data = json.loads(parts[1].strip())
                return_value = result_data.get("return_value")
                files_created = result_data.get("files_created", [])
            except json.JSONDecodeError:
                pass

        error = stderr.strip() if proc.returncode != 0 else None

        return SandboxResult(
            stdout=stdout.strip(),
            stderr=stderr.strip(),
            return_value=return_value,
            files_created=files_created,
            error=error,
        )
