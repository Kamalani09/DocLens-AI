"""Keep native PDF indexing failures outside the Windows web server."""
import json
import subprocess
import sys
from pathlib import Path

from core import parse
from runtime_v2 import pack, unpack


def parse_upload(raw, captions=False):
    if sys.platform != 'win32':
        return parse(raw, captions)
    if len(raw) > 15 * 1024 * 1024 or b'%PDF' not in raw[:1024]:
        raise ValueError('Choose a PDF under 15 MB.')
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(int(captions))],
            input=raw, capture_output=True, timeout=1800 if captions else 300,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        raise ValueError('PDF preparation timed out. Try fewer pages or disable image descriptions.') from None
    if result.returncode:
        raise ValueError(f'PDF reader stopped ({result.returncode:#x}). Try exporting a new PDF or uploading a smaller page range.')
    payload = json.loads(result.stdout)
    if 'error' in payload:
        raise ValueError(payload['error'])
    return unpack(payload['parts']), unpack(payload['plain'])


if __name__ == '__main__':
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        try:
            parts, plain = parse(sys.stdin.buffer.read(), sys.argv[1] == '1')
            payload = dict(parts=pack(parts), plain=pack(plain))
        except ValueError as exc:
            payload = dict(error=str(exc))
        except Exception:
            payload = dict(error='PDF preparation failed. Check PDF integrity, OCR and local model availability.')
    sys.stdout.buffer.write(json.dumps(payload).encode())
