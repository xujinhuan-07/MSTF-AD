(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const ns = 'http://www.w3.org/2000/svg';
  let importVersion = 0, researchVersion = 0, controller;
  function clearImport() {
    importVersion++;
    if (controller) controller.abort();
    $('import-result').hidden = true;
    $('import-download').removeAttribute('href');
    $('import-status').dataset.error = 'false';
    $('import-status').textContent = '设置已更新，点击检测新片段。';
    $('import-run').disabled = false;
  }
  ['import-file','import-channel','import-sampling','import-budget'].forEach(id => $(id).addEventListener('change', clearImport));
  function svgElement(tag, attrs, text) {
    const node = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key,value]) => node.setAttribute(key,value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function plot(result) {
    const svg = $('import-wave'); svg.replaceChildren();
    const values = result.points.map(p=>p[1]);
    const min = Math.min(...values), max = Math.max(...values), spread=max-min||1;
    const x=t=>110+t/result.duration*750, y=v=>180-(v-min)/spread*145;
    for(let i=0;i<4;i++) {
      const yy=35+i*145/3, value=max-i*spread/3;
      svg.append(svgElement('line',{x1:110,x2:860,y1:yy,y2:yy,stroke:'#ffffff12'}));
      svg.append(svgElement('text',{x:100,y:yy+4,fill:'#9eb4c5','font-size':14,'text-anchor':'end'},Number(value.toPrecision(3)).toString()));
    }
    let d='';
    result.points.forEach((point,i)=>{
      const disconnected=!i || point[0]-result.points[i-1][0]>3*result.sampling;
      d+=(disconnected?'M':'L')+x(point[0])+','+y(point[1]);
    });
    svg.append(svgElement('path',{d,fill:'none',stroke:result.alert?'#eeb58f':'#80dfd1','stroke-width':2,'stroke-linejoin':'round'}));
    // Original points remain available even across isolated sampling gaps.
    result.points.forEach(point=>{
      const dot=svgElement('circle',{cx:x(point[0]),cy:y(point[1]),r:1.6,fill:'#b6e6e0'});
      dot.append(svgElement('title',{},point[0]+' 秒 / '+point[1])); svg.append(dot);
    });
    for(let i=0;i<5;i++)svg.append(svgElement('text',{x:x(result.duration*i/4),y:211,fill:'#9eb4c5','font-size':14,'text-anchor':'middle'},(result.duration*i/4).toFixed(0)+' s'));
  }
  $('import-form').addEventListener('submit', async event => {
    event.preventDefault();
    clearImport();
    const version=importVersion, file=$('import-file').files[0];
    $('import-run').disabled=true;
    $('import-status').textContent='正在校验文件并执行本机模型检测…';
    controller=new AbortController();
    const requestController=controller, timeout=setTimeout(()=>requestController.abort(),30000);
    try {
      if(!file)throw new Error('请选择 CSV 文件。');
      if(file.size>1048576)throw new Error('CSV 大小不能超过 1 MB。');
      const csv=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
      if(version!==importVersion)return;
      const response=await fetch('/api/import',{method:'POST',headers:{'Content-Type':'application/json'},signal:requestController.signal,body:JSON.stringify({csv,channel:$('import-channel').value,sampling:$('import-sampling').value,budget:$('import-budget').value})});
      const result=await response.json();
      if(!response.ok)throw new Error(result.error||'检测失败，请重试。');
      if(version!==importVersion)return;
      $('import-meta').textContent=result.channel+' / '+result.count+' 个实测点 / '+result.inference_ms+' ms';
      $('import-verdict').textContent=result.alert?'发现异常，建议复查':'当前分数未触发告警';
      $('import-verdict').style.color=result.alert?'#eeb58f':'#80dfd1';
      $('import-score').textContent=result.score.toFixed(4)+' / '+result.threshold.toFixed(4);
      $('import-notes').textContent=result.notes.join(' ');
      $('import-download').href='/api/download?'+new URLSearchParams({kind:'import',id:result.id});
      plot(result); $('import-result').hidden=false;
      $('import-status').textContent='检测完成。当前文件没有人工标注，结果用于辅助复查。';
    } catch(error) {
      if(version!==importVersion)return;
      $('import-status').dataset.error='true';
      $('import-status').textContent=error.name==='AbortError'?'检测超时，请确认系统仍在运行并重试。':error.name==='TypeError'?'文件需为 UTF-8 CSV，或连接已中断，请检查后重试。':error.message;
    } finally {clearTimeout(timeout);if(version===importVersion)$('import-run').disabled=false;}
  });
  const labels={mode:'特征组合',model:'模型',policy:'阈值策略',budget:'校准预算',family:'模型类别',seed_count:'种子数',recall:'召回率',fpr:'误报率',average_precision:'AP',pauc_01:'标准化 pAUC(1%)',precision:'精确率',window_fpr:'窗口误报率',anomaly_hit:'异常检出数',rare_hit:'稀有正常触发数',anomaly_hit_mean:'异常检出均值',window_fpr_mean:'窗口误报率均值',false_episodes_per_channel_day:'误报次数/有效通道日',false_episodes_per_channel_day_mean:'误报次数/有效通道日均值',anomaly_low_background_hit_mean:'低背景命中均值',ordinary_alert_hours:'普通正常告警小时',ordinary_alert_hours_mean:'普通正常告警小时均值',anomaly_low_background_hit:'低背景命中数'};
  const names={none:'不增加特征',dynamics:'动态特征',gaps:'采样缺口',stability:'稳定性',stability_gaps:'稳定性+缺口',stability_dynamics:'稳定性+动态',gaps_dynamics:'缺口+动态',stability_gaps_dynamics:'全部新特征',fixed:'固定阈值',rolling_quantile:'滚动分位数',rolling_median_shift:'滚动中位数平移',full:'完整上下文',cross_channel:'跨通道上下文',history:'自身历史',ridge_full:'Ridge 完整上下文',ridge_history:'Ridge 自身历史',neural:'神经网络',linear:'线性对照'};
  Object.assign(names,{long_history:'自身长时历史',linear_full:'线性完整上下文',linear_none:'线性无上下文',linear_single_fit:'线性单次拟合',historical_std_rolling:'历史标准差参考',historical_logistic_fixed:'历史逻辑回归参考',historical_engineering_reference:'历史工程参考',global_std:'全局标准差',logistic_regression:'逻辑回归',random_forest:'随机森林',mstf:'MSTF-AD',mstf_supported:'MSTF 支持分支',hybrid_std_mstf:'标准差与 MSTF 混合',local_residual:'局部残差',causal_normalized:'输入工况校正',raw_matched:'成对原始输入'});
  async function research() {
    const version=++researchVersion, study=$('research-study').value;
    $('research-table').replaceChildren();$('research-download').removeAttribute('href');
    $('research-conclusion').textContent='';$('research-scope').textContent='';$('research-source').textContent='';
    $('research-status').textContent='正在读取已完成实验…';
    try {
      const response=await fetch('/api/research?'+new URLSearchParams({study}),{cache:'no-store'});
      const result=await response.json();if(!response.ok)throw new Error(result.error);
      if(version!==researchVersion)return;
      $('research-status').textContent=result.available?result.rows.length+' 条记录 / 探索性结果 / 未自动部署':'未包含实验明细';
      $('research-scope').textContent=result.scope+(study==='context'?' 神经配置为三种子均值；线性对照和历史工程参考另列，不作为三次重复。':'');$('research-conclusion').textContent=result.conclusion;
      $('research-source').textContent=result.source||'';
      if(!result.available)return;
      const cols=result.columns.filter(c=>c in labels);
      const table=document.createElement('table'),head=document.createElement('thead'),tr=document.createElement('tr');
      cols.forEach(c=>{const th=document.createElement('th');th.textContent=labels[c];tr.append(th);});head.append(tr);table.append(head);
      const body=document.createElement('tbody');
      result.rows.forEach(row=>{const tr=document.createElement('tr');cols.forEach(c=>{const td=document.createElement('td'),v=row[c];td.textContent=v===null?'—':typeof v==='number'?(c.includes('fpr')||['budget','recall','precision'].includes(c)?(v*100).toFixed(2)+'%':Number.isInteger(v)?v:v.toFixed(4)):(v==='none'&&study==='context'?'无上下文控制':names[v]||v);tr.append(td);});body.append(tr);});table.append(body);$('research-table').append(table);
      $('research-download').href='/api/download?'+new URLSearchParams({kind:'research',study});
    }catch(error){if(version===researchVersion)$('research-status').textContent=error.message||'读取失败，请重新选择实验。';}
  }
  $('research-study').addEventListener('change',research);research();
})();
