"""Verify an independently installed environment against an extracted release."""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    workspace=args.workspace.resolve(); python=args.python.resolve(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for key in ['PYTHONPATH','PYTHONHOME']:env.pop(key,None)
    env['PYTHONNOUSERSITE']='1';env['PYTHONUTF8']='1'
    checks=[]
    def run(name,command,timeout=360,expected_code=0):
        result=subprocess.run(command,cwd=workspace,env=env,capture_output=True,timeout=timeout)
        (out/(name+'.log')).write_bytes(result.stdout+result.stderr)
        checks.append(dict(name=name,passed=result.returncode==expected_code,returncode=result.returncode,expected_returncode=expected_code))
        print(name+': '+('PASS' if result.returncode==expected_code else 'FAIL'),flush=True)
        return result
    audit_code="""
import importlib.metadata,importlib.util,json,site,sys
from pathlib import Path
names=['numpy','pandas','scipy','sklearn','torch','matplotlib','streamlit','altair','xgboost']
prefix=Path(sys.prefix).resolve()
origins={name:str(Path(importlib.util.find_spec(name).origin).resolve()) for name in names}
valid=sys.prefix!=sys.base_prefix and not site.ENABLE_USER_SITE and all(Path(p).is_relative_to(prefix) for p in origins.values())
print(json.dumps(dict(isolated=valid,prefix=sys.prefix,base_prefix=sys.base_prefix,python=sys.version,user_site=site.ENABLE_USER_SITE,origins=origins,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}),indent=2))
sys.exit(0 if valid else 1)
"""
    audit=run('isolation',[str(python),'-I','-c',audit_code])
    if audit.returncode:raise RuntimeError('The selected environment is not isolated')
    run('dependency_check',[str(python),'-I','-m','pip','check'])
    frozen=run('installed_versions',[str(python),'-I','-m','pip','freeze','--all'])
    (out/'requirements-resolved.txt').write_bytes(frozen.stdout)
    run('preflight',[str(python),'-B','preflight.py','--full-data','--output',str(out/'preflight.json')])
    tests=run('full_tests',[str(python),'-B','-m','unittest','discover','-s','tests','-v'],timeout=600)
    match=re.search(rb'Ran (\d+) tests',tests.stdout+tests.stderr)
    test_count=int(match.group(1)) if match else None
    # Exercise an actual missing resource in this disposable extraction, then restore it.
    resource=workspace/'web/workflow.js';backup=workspace/'web/workflow.js.acceptance-backup'
    if backup.exists():raise RuntimeError('A prior verification backup exists; do not overwrite it')
    if not resource.resolve().is_relative_to(workspace):raise RuntimeError('Invalid verification target')
    original=hashlib.sha256(resource.read_bytes()).hexdigest()
    resource.rename(backup)
    try:
        missing=run('missing_resource',[str(python),'-B','preflight.py','--output',str(out/'missing_resource.json')],expected_code=1)
        data=json.loads((out/'missing_resource.json').read_text(encoding='utf-8'))
        expected=missing.returncode==1 and any(c['name']=='resources' and not c['passed'] and 'workflow.js' in c['detail'] for c in data['checks'])
        checks[-1]['passed']=expected;checks[-1]['expected_returncode']=1
    finally:backup.rename(resource)
    checks.append(dict(name='resource_restored',passed=hashlib.sha256(resource.read_bytes()).hexdigest()==original))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    log=out/'startup.log'
    # Python entry does not require relaxing PowerShell script policy.
    command=[str(python),'-B',str(workspace/'launch_demo.py'),'--port',str(port)]
    with log.open('wb') as stream:
        process=subprocess.Popen(command,cwd=workspace,env=env,stdout=stream,stderr=subprocess.STDOUT)
        ready=False;detail=''
        try:
            deadline=time.monotonic()+45
            while time.monotonic()<deadline and process.poll() is None:
                try:
                    with urlopen(f'http://127.0.0.1:{port}/api/health',timeout=1) as response:
                        ready=json.load(response).get('status')=='ready'
                    if ready:break
                except OSError:time.sleep(.25)
            if ready:
                with urlopen(f'http://127.0.0.1:{port}/api/diagnosis?id=13',timeout=10) as response:result=json.load(response)
                with urlopen(f'http://127.0.0.1:{port}/',timeout=10) as response:page=response.read().decode('utf-8')
                with urlopen(f'http://127.0.0.1:{port}/api/research?study=context',timeout=10) as response:research=json.load(response)
                ready=result['segment']==13 and result['alert']==1 and 'import-form' in page and research['available']
                (out/'startup_responses.json').write_text(json.dumps(dict(diagnosis=result,research_rows=len(research['rows'])),ensure_ascii=False,indent=2),encoding='utf-8')
            else:detail='Launcher did not become ready; see startup.log'
        finally:
            # Stop the owned launcher tree only; leave the user's other demo service alone.
            if process.poll() is None:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                process.wait(timeout=10)
        checks.append(dict(name='launcher_and_http',passed=ready,detail=detail))
    summary=dict(checked_utc=datetime.now(timezone.utc).isoformat(),passed=all(c['passed'] for c in checks),
                 environment=json.loads(audit.stdout.decode('utf-8')),workspace=str(workspace),checks=checks,
                 full_test_count=test_count,scope='Fresh venv from official PyPI wheels on the same physical Windows machine; no inherited site-packages',
                 browser_file_upload='Not performed: prior browser file-selection authorization was declined',
                 second_physical_machine_tested=False)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=summary['passed'],tests=test_count,summary=str(out/'summary.json'))),flush=True)
    return 0 if summary['passed'] else 1


if __name__=='__main__':sys.exit(main())
