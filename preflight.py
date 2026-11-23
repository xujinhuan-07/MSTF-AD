"""Offline readiness check; does not retrain, download or change model artifacts."""
import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parent
REQUIRED = ['numpy','pandas','scipy','sklearn','matplotlib','torch']
FILES = ['data/opssat/dataset.csv','data/opssat/segments.csv','outputs/demo_model/manifest.json',
         'outputs/demo_model/weights.pt','outputs/demo_model/preprocessing.npz',
         'outputs/demo_model/development_split.csv','outputs/demo_model/test_predictions.csv',
         'outputs/mstf/metrics.csv','outputs/mstf_test/metrics.csv','outputs/esa_rolling/group_policy_metrics.csv',
         'outputs/esa_rolling/unique_events.csv','web/index.html','web/dashboard.js','web/workflow.js',
         'web/theme.css','web/explanations.css','web/workflow.css','assets/Geist.ttf']
FILES += [f'outputs/esa_rolling/channel_{c}/{f}' for c in range(41,47)
          for f in ['policy_metrics.csv','event_predictions.csv']]


def run(full_data=False):
    checks=[]
    def record(name,passed,detail): checks.append(dict(name=name,passed=bool(passed),detail=detail))
    missing=[name for name in REQUIRED if importlib.util.find_spec(name) is None]
    record('dependencies',not missing, '缺少依赖：'+', '.join(missing) if missing else '演示依赖可用')
    absent=[name for name in FILES if not (ROOT/name).is_file()]
    record('resources',not absent, '缺少文件：'+', '.join(absent) if absent else '演示资源齐全')
    if not missing and not absent:
        try:
            from server import TelemetryService
            service=TelemetryService()
            result=service.diagnosis({'id':'13'})
            expected=float(service.recorded.loc[13,'score'])
            record('verified_model_and_data',True,'公开数据与模型文件校验通过')
            record('cpu_inference',abs(result['score']-expected)<1e-5,
                   f"片段 13 CPU 分数误差 {abs(result['score']-expected):.3g}")
            for name in ['quality','adaptation','input','context','conditional']:
                from research_archive import research
                record('research_'+name,research({'study':name})['available'],'探索记录资源')
        except Exception as error:
            record('load_and_inference',False,str(error))
    if full_data and not missing:
        try:
            from esa_audit import ESA_DATA, CHANNELS, verify_channel, load_events
            for channel in CHANNELS:verify_channel(ESA_DATA/f'{channel}.zip',channel)
            load_events(ESA_DATA)
            record('esa_original_archives',True,'六通道归档与事件标注校验通过')
        except Exception as error:record('esa_original_archives',False,str(error))
    packages={}
    for name in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','streamlit','altair','xgboost']:
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return dict(passed=all(c['passed'] for c in checks),checks=checks,python=sys.version,
                platform=platform.platform(),packages=packages,
                scope='当前解释器与当前目录的依赖、资源和推理检查；独立安装与实体换机结论以对应验收记录为准')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-data',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=run(args.full_data)
    for check in result['checks']:print(('PASS ' if check['passed'] else 'FAIL ')+check['name']+': '+check['detail'])
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['passed'] else 1


if __name__=='__main__':sys.exit(main())
