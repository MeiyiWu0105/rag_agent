"""Archive only executable/runtime/default settings; never ship user data."""
import hashlib
import json
import os
from pathlib import Path
import zipfile


def main():
    project = Path(__file__).resolve().parent
    source = project / 'dist' / 'RAGPortable'
    allowed = {'RAG.exe', '_internal', 'rag.bat', 'portable.json', 'PORTABLE_README.txt'}
    present = {p.name for p in source.iterdir()}
    if present != allowed:
        raise RuntimeError(f'Expected a clean distribution folder; unexpected/missing entries: {present ^ allowed}')
    settings = json.loads((source / 'portable.json').read_text(encoding='utf-8'))
    if any('key' in key.lower() or 'token' in key.lower() for key in settings):
        raise RuntimeError('Credentials must not appear in portable.json.')
    files = sorted(p for p in source.rglob('*') if p.is_file())
    output = project / 'release'
    output.mkdir(exist_ok=True)
    target = output / 'RAGPortable_Windows_x64.zip'
    temporary = target.with_suffix('.zip.tmp')
    print(f'Compressing {len(files)} files...', flush=True)
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, (Path('RAGPortable') / path.relative_to(source)).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError('Archive CRC failed: ' + bad)
    os.replace(temporary, target)
    digest = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
    target.with_suffix('.sha256').write_text(digest + '  ' + target.name + '\n', encoding='ascii')
    print(json.dumps({'path': str(target), 'size_bytes': target.stat().st_size,
                      'files': len(files), 'sha256': digest}), flush=True)


if __name__ == '__main__':
    main()
