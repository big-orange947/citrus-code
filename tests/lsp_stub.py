"""Deterministic stdio peer for language-server integration tests."""
import json
import sys
import time


def send(**message):
    data = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data)
    sys.stdout.buffer.flush()


def run(mode):
    stdin = sys.stdin.buffer
    span = {"start": {"line": 0, "character": 1}, "end": {"line": 0, "character": 3}}
    diagnostics = [{"message": "错误", "range": span, "severity": 1}]
    while True:
        line = stdin.readline()
        if not line:
            return
        size = int(line.split(b":")[1])
        assert stdin.readline() == b"\r\n"
        data = json.loads(stdin.read(size))
        method = data.get("method")
        params = data.get("params")
        number = data.get("id")
        if method == "initialize":
            capabilities = {"textDocumentSync": {"change": 2}}
            if mode == "rust":
                assert params["capabilities"]["experimental"]["serverStatusNotification"]
            if mode == "pull":
                capabilities["diagnosticProvider"] = {}
            send(id="config", method="workspace/configuration", params={"items": [{"section": "test"}]})
            pending = number
        elif number == "config":
            assert data["result"] == [None]
            name = "rust-analyzer" if mode == "rust" else "stub"
            send(id=pending, result={"capabilities": capabilities, "serverInfo": {"name": name}})
        elif method in ("textDocument/didOpen", "textDocument/didChange"):
            document = params["textDocument"]
            uri = document["uri"]
            if mode == "rust":
                send(method="experimental/serverStatus", params={"quiescent": False})
                time.sleep(0.1)
                send(method="experimental/serverStatus", params={"quiescent": True})
            if method.endswith("didChange"):
                change = params["contentChanges"][0]
                assert change["range"]["end"] == {"line": 5, "character": 0}
                assert change["text"] == "broken\n"
                send(method="textDocument/publishDiagnostics", params={"uri": uri, "version": 1, "diagnostics": []})
            if mode == "many":
                issues = [{"severity": 2, "message": f"existing {i}", "range": span} for i in range(248)]
                if document["version"] == 2:
                    issues.extend({"severity": 2, "message": f"new {i}", "range": span} for i in range(10))
                    issues.extend(diagnostics)
                send(method="textDocument/publishDiagnostics", params={**document, "diagnostics": issues})
            if mode == "push":
                send(method="textDocument/publishDiagnostics", params={
                    **document, "diagnostics": diagnostics if document["version"] == 2 else []})
        elif method == "textDocument/diagnostic":
            send(id=number, result={"kind": "full", "items": diagnostics})
        elif method == "textDocument/definition":
            if mode == "crash":
                return
            assert params["position"] == {"line": 4, "character": 9}
            send(id=number, result=[{"targetUri": uri, "targetSelectionRange": span}])
        elif method == "textDocument/hover":
            if mode == "stall":
                time.sleep(60)
            send(id=number, result={"contents": {"kind": "markdown", "value": "triple(n)"}})
        elif method == "shutdown":
            send(id=number, result=None)
        elif method == "exit":
            return


if __name__ == "__main__":
    run(sys.argv[1])
