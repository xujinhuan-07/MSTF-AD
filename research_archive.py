"""Allowlisted, descriptive views of completed exploratory work."""
import json
import pandas as pd
from opssat import ROOT

STUDIES = {
    'quality': ('OPSSAT 新特征拆分', 'quality_ablation/primary_summary.csv',
                '官方训练集内重复开发；8 组特征组合，normal_rank 阈值，1% 预算。不是新的官方测试结论。',
                '稳定性与缺口组合值得后续验证；尚未替换演示模型。'),
    'adaptation': ('ESA 参考隔离与支持分支', 'esa_adaptation/group_metrics_reviewed.csv',
                   '六通道追加回放；同批 CPU 神经控制，与历史 CUDA 结果分别记录。',
                   '候选未通过召回与误报联合门槛。'),
    'input': ('ESA 输入工况校正', 'esa_input_adaptation/group_metrics.csv',
              '六通道 post-warm-up 成对回放；0.1% / 0.5% / 1% 预算与三种阈值。',
              '误报减少伴随事件漏检，联合目标未达成。'),
    'context': ('ESA 历史与跨通道上下文', 'esa_context/primary_summary.csv',
                '固定阈值、0.1% 预算；三个种子的描述性汇总，来自同一任务。',
                '完整上下文保住标准召回，但背景告警过高，主候选未通过。'),
    'conditional': ('ESA 正常关系预测', 'esa_conditional/primary_summary.csv',
                    '固定阈值、0.1% 预算；确定性 Ridge 对照，不伪造随机种子重复。',
                    '完整上下文未整体超过自身历史或标准差参考。'),
}


def research(params):
    study = params.get('study', 'quality')
    if study not in STUDIES:
        raise ValueError('请选择已完成的实验记录。')
    title, path, scope, conclusion = STUDIES[study]
    file = ROOT / 'outputs' / path
    if not file.is_file():
        return dict(available=False, study=study, title=title, scope=scope,
                    conclusion='该实验明细未包含在当前安装中。', rows=[], columns=[], studies=catalog())
    frame = pd.read_csv(file)
    # Keep the saved rows unmodified; the UI distinguishes units explicitly.
    rows = json.loads(frame.to_json(orient='records', double_precision=15))
    return dict(available=True, study=study, title=title, scope=scope, conclusion=conclusion,
                columns=list(frame.columns), rows=rows, source='outputs/'+path,
                deployed=False, studies=catalog())


def catalog():
    return [dict(id=key, title=value[0]) for key, value in STUDIES.items()]


def research_csv(params):
    study = params.get('study', 'quality')
    if study not in STUDIES:
        raise ValueError('请选择已完成的实验记录。')
    file = ROOT / 'outputs' / STUDIES[study][1]
    if not file.is_file():
        raise ValueError('当前安装未包含该实验明细。')
    return f'research_{study}.csv', pd.read_csv(file).to_csv(index=False).encode('utf-8-sig')
