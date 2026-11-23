"""Package course evidence and verify a new extraction using the current Python."""
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def build():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination=ROOT/'dist'/stamp;destination.mkdir(parents=True,exist_ok=False)
    candidates=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.py','.ps1','.cmd','.txt','.md','.json'}]
    for name in ['web','assets','tests','data','outputs','docs','examples','sources','.streamlit','frontend-concept']:
        candidates.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                          and '.download' not in p.parts and p.suffix not in {'.pyc','.part','.pdf'})
    # The archive's own digest and acceptance result are created after sealing it.
    # Do not embed the prior batch's mutable source-workspace pointer.
    files=sorted(p for p in set(candidates) if p != ROOT/'outputs/release_acceptance.json')
    needed=sum(p.stat().st_size for p in files)
    if shutil.disk_usage(destination).free < needed*3:
        raise RuntimeError('Insufficient space for archive and independent extraction')
    archive=destination/'MSTF-AD-coursework.zip';manifest=[];started=time.perf_counter()
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for index,path in enumerate(files):
            relative=path.relative_to(ROOT).as_posix()
            h=hashlib.sha256()
            with path.open('rb') as source,z.open('MSTF-AD/'+relative,'w',force_zip64=True) as target:
                for block in iter(lambda:source.read(1024*1024),b''):h.update(block);target.write(block)
            manifest.append(dict(path=relative,bytes=path.stat().st_size,sha256=h.hexdigest()))
            if index%100==0:print(f'Packaged {index+1}/{len(files)} files',flush=True)
        metadata=dict(created_utc=stamp,files=manifest,scope='Code, data subset, weights and completed experimental evidence; Word report deferred')
        z.writestr('MSTF-AD/RELEASE_MANIFEST.json',json.dumps(metadata,ensure_ascii=False,indent=2))
    digest=sha256(archive)
    (destination/'SHA256SUMS.txt').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    print('Checking archive and extracting...',flush=True)
    extraction=destination/'acceptance';extraction.mkdir()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target=(extraction/info.filename).resolve()
            if not target.is_relative_to(extraction.resolve()):raise ValueError('Unsafe archive path')
        if z.testzip() is not None:raise ValueError('Archive CRC failure')
        z.extractall(extraction)
    workspace=extraction/'MSTF-AD'
    for item in manifest:
        if sha256(workspace/item['path']) != item['sha256']:raise ValueError('Extracted checksum mismatch: '+item['path'])
    commands=[['preflight.py','--full-data','--output','outputs/clean_directory_preflight.json'],
              ['-m','unittest','discover','-s','tests','-p','test_imports.py','-v']]
    checks=[]
    for command in commands:
        result=subprocess.run([sys.executable,'-B',*command],cwd=workspace,capture_output=True,timeout=180)
        checks.append(dict(command=command,returncode=result.returncode))
        (destination/('preflight.log' if command[0]=='preflight.py' else 'http_acceptance.log')).write_bytes(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Extracted acceptance check failed; see '+str(destination))
    result=dict(passed=True,archive=str(archive.relative_to(ROOT)),archive_sha256=digest,
                python_executable=sys.executable,isolated_venv=sys.prefix!=sys.base_prefix,
                bytes=archive.stat().st_size,files=len(files),uncompressed_bytes=needed,
                all_extracted_hashes_verified=True,checks=checks,seconds=round(time.perf_counter()-started,1),
                acceptance_directory=str(workspace.relative_to(ROOT)),
                limitation='Same physical Windows computer; a second physical computer was not tested. See outputs/clean_environment/summary.json for fresh-install evidence. No Word report included.')
    (destination/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'outputs/release_acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':build()
