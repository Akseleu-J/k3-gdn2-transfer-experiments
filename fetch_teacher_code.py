"""Fetch the teacher's source files at a pinned Hugging Face revision and verify their git blob ids. Code only, no weights.

Usage: python -I fetch_teacher_code.py <empty output directory>
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

REV = 'f831ab66814297da540d832a5235f8e904f29d06'
FILES = {'modeling_kimi_linear.py': 'b8c41e8bfce768d74d8da3a37e693f5ee43876a0',
         'configuration_kimi_k3.py': 'b38c4f8fcab1ce295aea236772ea1cba57f978c9',
         'config.json': 'd7f26ead420b1d967f2759679dbebc65edfcff93'}

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
for name, oid in FILES.items():
    req = urllib.request.Request(f'https://huggingface.co/moonshotai/Kimi-K3/resolve/{REV}/{name}', headers={'User-Agent': 'ci-fetch'})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(1 << 20)
    got = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    if got != oid:
        raise SystemExit(f'{name}: git blob id {got} differs from the pinned {oid}')
    (out / name).write_bytes(data)
    print(f'[OK] {name} {len(data)} bytes, blob {got}')
