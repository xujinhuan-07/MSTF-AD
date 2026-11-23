"""Start the local demo without requiring PowerShell script execution permission."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--legacy',action='store_true')
    args=parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Port must be between 1024 and 65535')
    from preflight import run
    result=run()
    for check in result['checks']:
        print(('PASS ' if check['passed'] else 'FAIL ')+check['name']+': '+check['detail'],flush=True)
    if not result['passed']:
        print('Startup checks failed. See the missing dependency or resource above.',flush=True)
        return 1
    if args.legacy:
        return subprocess.call([sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('app.py')),
                                '--server.address','127.0.0.1','--server.port',str(args.port),
                                '--server.headless','true','--browser.gatherUsageStats','false'])
    from server import main as serve
    sys.argv=[sys.argv[0],'--port',str(args.port)]
    serve()
    return 0


if __name__=='__main__':sys.exit(main())
