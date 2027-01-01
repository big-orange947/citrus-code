"""Single-use subprocess entry point for a local background command."""
import asyncio
import json
import sys

from ..coding.worker import run_worker
from .process_guard import supervise_cli_processes

if __name__ == "__main__":
    payload = json.loads(sys.stdin.buffer.read())
    supervise_cli_processes(allow_workers=False)
    asyncio.run(run_worker(**payload))
