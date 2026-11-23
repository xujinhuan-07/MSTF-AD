# -*- coding: utf-8 -*-
"""Build offline comparison and defense aids from saved evidence, not report prose."""
import csv
import html
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
STYLE='''@font-face{font-family:Geist;src:url('../assets/Geist.ttf')}*{box-sizing:border-box}body{margin:0;background:#0b1e2c;color:#e8f0f5;font:16px/1.8 Geist,"Microsoft YaHei",sans-serif}main{max-width:1180px;margin:auto;padding:55px 40px}h1{font-size:36px;font-weight:500;line-height:1.3}h2{font-size:24px;font-weight:500;color:#8fe2d6;margin-top:40px}h3{font-size:18px;font-weight:500}p{max-width:82ch;color:#b9cbd7}a{color:#9fe8dd}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.7}th,td{text-align:left;vertical-align:top;padding:13px;border-bottom:1px solid #ffffff20}th{color:#8fe2d6;font-weight:500}.scroll{overflow:auto}.note{border-left:3px solid #eeb58f;padding:5px 22px;margin:30px 0;background:#ffffff05}.note p{color:#ead0b8}.tag{font-size:13px;color:#9db8ca}.page{padding-bottom:35px}.metric{font-size:24px;color:#eeb58f}li{margin:10px 0;color:#b9cbd7}footer{border-top:1px solid #ffffff22;margin-top:45px;padding-top:20px;color:#94aabb;font-size:13px}@media(max-width:650px){main{padding:30px 20px}h1{font-size:29px}table{min-width:800px}}@media print{@page{size:A4;margin:18mm}body{background:white;color:#152632;font-size:12px}main{padding:0;max-width:none}p,li,footer{color:#243e50}h1{font-size:26px}h2,th{color:#165e67}a{color:#17636a}th,td{border-color:#bbb;padding:7px}.note p{color:#69462c}.page{break-after:page}.page:last-of-type{break-after:auto}.scroll{overflow:visible}table{font-size:10px;min-width:0}tr{break-inside:avoid}.metric{color:#69462c}}'''


def document(title,body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+STYLE+'</style><main>'+body+'<footer>遥测实验室 / 材料核对日期 2026-11-22 / 本材料为项目证据与演示辅助，不是课程 Word 报告。</footer></main></html>'


def build():
    target=ROOT/'docs';target.mkdir(exist_ok=True)
    source=json.loads((ROOT/'sources/verified_comparison.json').read_text(encoding='utf-8'))
    metrics=pd.read_csv(ROOT/'outputs/mstf_test/metrics.csv')
    current=metrics[metrics.model.eq('mstf')&metrics.budget.eq(.05)]
    own={key:float(current[key].mean()) for key in ['f1','recall','fpr','average_precision']}
    rows=[]
    for study in source['studies']:
        for result in study['reported']:
            rows.append(dict(study=study['title'],dataset=study['dataset'],model=result['model'],
                             metrics=json.dumps({k:v for k,v in result.items() if k!='model'},ensure_ascii=False),
                             training=study['training'],threshold=study['threshold'],input=study['input'],
                             comparability=study['comparability'],source=study['source'],locator=study['locator']))
    with (target/'published_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    body='<p class="tag">同数据集公开研究 / 可审阅协议对照</p><h1>先对齐实验，再比较数字</h1><p>本表核对 OPSSAT-AD 与 ESA-ADB 的任务、训练量、输入、阈值和评价口径。公开论文结果作为背景参照；本项目的直接增益判断依据同协议重训基线。</p>'
    for study in source['studies']:
        esc=lambda key:html.escape(study[key])
        body+='<h2>'+esc('title')+'</h2><p><a href="'+esc('source')+'">一手来源</a> / '+esc('locator')+'</p><div class="scroll"><table><tr><th>数据与输入</th><th>训练与阈值</th><th>公开结果</th></tr><tr><td>'+esc('dataset')+'<br>'+esc('input')+'</td><td>'+esc('training')+'<br>'+esc('threshold')+'</td><td>'
        for result in study['reported']:
            body+=html.escape(result['model'])+'：'+html.escape('；'.join(k+' = '+str(v) for k,v in result.items() if k!='model'))+'<br>'
        body+='</td></tr></table></div><div class="note"><p>'+esc('comparability')+'</p></div>'
    body+='<h2>本项目对应结果与限制</h2><p>'+html.escape(source['current_project']['opssat'])+'</p><p class="metric">MSTF-AD：F1 '+f"{own['f1']:.4f}"+' / 召回 '+f"{own['recall']*100:.2f}%"+' / FPR '+f"{own['fpr']*100:.2f}%"+' / AP '+f"{own['average_precision']:.4f}"+'</p><p>以上来自 outputs/mstf_test/metrics.csv，5% 校准预算、三个种子均值；不等同于网页现场推理的单个演示模型。</p><p>'+html.escape(source['current_project']['esa'])+'</p><p>标准差滚动分位数在 0.1% 校准预算下检出 27/29 个真正异常，稀有正常触发 10/36，误报告警约 0.130 次/有效通道日。此结果不是 ESA 论文的 corrected event-wise F0.5。</p><div class="note"><p>'+html.escape(source['interpretation'])+'</p></div><p>原始数值与定位：sources/verified_comparison.json；可复制表：docs/published_comparison.csv。原基准全文直连在本次核对中受限，表 3 已由出版方索引核验；没有将未取得的内容标记为全文已读。</p>'
    body=body.replace('原基准全文直连在本次核对中受限，表 3 已由出版方索引核验；没有将未取得的内容标记为全文已读。','原基准表 3（第 7 页）与 ESA 期刊版表 4（第 13 页）已按出版方 PDF 提取并逐页目视核对。')
    (target/'published_comparison.html').write_text(document('公开研究协议对照',body),encoding='utf-8')
    defense='''<section class="page"><p class="tag">演示与答辩辅助 / 建议 8–10 分钟</p><h1>小卫星遥测异常检测<br>与低误报告警</h1><h2>要回答的问题</h2><p>在限制误报的同时，能否保留更多真正异常？既看片段分类，也看连续遥测中的事件检出与告警负担。</p><h2>开场要点</h2><ul><li>OPSSAT-AD 是已截取片段分类；ESA 是多年连续回放，两个任务分别训练评价。</li><li>方法主体是多尺度时序与 18 项统计特征融合，缺口保留有效掩码。</li><li>贡献包含可复现的同协议对照、事件得失审核、判定依据和可运行系统。</li></ul><div class="note"><p>不能把界面效果、多个种子或单项高分说成任务泛化能力已得到证明。</p></div></section>
<section class="page"><h1>现场演示路线</h1><table><tr><th>时间</th><th>操作</th><th>说明</th></tr><tr><td>0–1 分钟</td><td>实验总览</td><td>2123 片段、9 通道；ESA 六通道约 441.8 万有效测试窗口。</td></tr><tr><td>1–3 分钟</td><td>波形诊断 / 片段 13</td><td>对照实测零值平台、分数与人工标注；展开判定依据，再下载贡献表。</td></tr><tr><td>3–4 分钟</td><td>导入 examples/CADC0872_sampling_1s.csv</td><td>选择 CADC0872、1 秒、5% 预算。使用真实模型重算；这是格式示例，不是新发现异常。</td></tr><tr><td>4–6 分钟</td><td>模型实验</td><td>比较同划分重训模型；切换后续探索，说明失败的联合门槛。</td></tr><tr><td>6–8 分钟</td><td>连续告警 / 六通道 / 标准差 / 0.1%</td><td>比较固定与滚动阈值，逐事件核对保留与丢失；不要只看事件总数。</td></tr><tr><td>8–10 分钟</td><td>公开研究对照与局限</td><td>说明协议差异、神经模型漂移未解决，以及后续验证需求。</td></tr></table></section>
<section class="page"><h1>结果讲解与证据</h1><h2>片段分类</h2><p>5% 校准预算下，MSTF-AD 三次平均召回 89.09%，测试误报率 0.24%，AP 约 0.987；随机森林召回 80.53%，误报率同为 0.24%。门控与拼接各有取舍，不能声称所有消融都证明门控更强。</p><p>证据：outputs/mstf_test/metrics.csv、paired_effects.csv。现场演示模型另有自己的 test_metrics.csv，检出 100/113。</p><h2>连续告警</h2><p>标准差滚动分位数保持同一 27 个异常检出，误报告警从 1.689 降到 0.130 次/有效通道日；仍漏掉 2 个事件。ESA 神经模型后续改进未整体超过此参考。</p><p>证据：outputs/esa_rolling/group_policy_metrics.csv、unique_events.csv，以及后续实验 assessment.json。</p><h2>解释范围</h2><p>Integrated Gradients 说明相对拟合集正常参考，哪些模型输入推动分数；数值核对不证明物理故障因果。编码位置不等同于原始采样点。</p></section>
<section class="page"><h1>常见追问</h1><h3>5% 预算为何不等于 5% 测试误报率？</h3><p>预算约束校准集的经验误报；测试沿用冻结阈值，不保证等于预算或未来上界。正常样本数量有限也限制阈值分辨率。</p><h3>为什么另留校准集？</h3><p>避免用测试标签挑选告警阈值。拟合和阈值选择分别完成，测试只评价已确定的模型与阈值。</p><h3>为什么模型检出 29/29 仍未通过？</h3><p>高召回可能发生在长期背景告警之中。必须同时审查误报窗口、告警时长、告警段数量及事件前背景。</p><h3>是否优于所有公开论文？</h3><p>不能这样下结论。公开研究训练量、输入和阈值不同；ESA 论文主表还将稀有正常与异常合并为目标。可直接比较的是本项目同协议基线。</p><h3>能直接导入任意卫星温度数据吗？</h3><p>不能保证。当前导入只支持九个已训练通道对应单位和物理含义的片段；换卫星或变量需要重新定义输入并独立验证。</p><h3>解释图是否说明具体器件故障？</h3><p>它解释模型的数值判定，不能据此确认器件故障或真实因果。</p></section>
<section class="page"><h1>上场前检查</h1><ul><li>运行 python -B preflight.py --full-data；全部通过再启动。</li><li>使用 launch_demo.ps1 -Python 指定已准备的解释器；浏览器打开 127.0.0.1:8501。</li><li>准备示例 CSV、误报和漏报片段；浏览器演示前关闭不必要的网络依赖。</li><li>核对模型文件、正式结果与探索结果的范围；不要现场重新训练。</li><li>若启动失败，先看 preflight 的缺失文件或依赖提示；若解释/导入失败，保留错误提示并重试。</li><li>断网可演示所有本地功能；论文链接需要联网，离线对照材料已有数值与出处。</li></ul><h2>提交边界</h2><p>包内包含代码、数据、模型与实验材料。课程 Word 报告按用户安排暂缓；成员信息与实际分工应由成员核实补充。当前验收在同一台机器的独立解压目录完成，不等同于另一台实体机或全新依赖安装验收。</p></section>'''
    defense=defense.replace('使用 launch_demo.ps1 -Python 指定已准备的解释器；浏览器打开 127.0.0.1:8501。','使用已准备的解释器运行 python -B launch_demo.py，或双击 launch_demo.cmd；浏览器打开 127.0.0.1:8501。')
    defense=defense.replace('当前验收在同一台机器的独立解压目录完成，不等同于另一台实体机或全新依赖安装验收。','已在同一台机器的独立解压目录、全新依赖环境完成验收；另一台实体机仍需验证。浏览器文件选择操作仍未完成自动验收。')
    (target/'defense_guide.html').write_text(document('演示与答辩手册',defense),encoding='utf-8')


if __name__=='__main__':build()
