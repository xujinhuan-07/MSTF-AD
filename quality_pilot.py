"""Capacity-matched training-only CV of observed signal-quality descriptors."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from datetime import datetime,timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from baselines import metrics,threshold_for_fpr
from improvement_pilot import nominal_threshold,write_json,scores
from mstf import MSTF
from opssat import ROOT,FILES,FEATURES,load_opssat
from preprocessing import SegmentPreprocessor
from quality_features import QUALITY_FEATURES,extract_quality


MODES=("original","capacity_control","quality")


def train(inputs,labels,rows,seed,device,heartbeat):
    torch.manual_seed(seed)
    model=MSTF(inputs[1].shape[1],"mstf").to(device)
    generator=torch.Generator().manual_seed(seed+23)
    loader=DataLoader(TensorDataset(*(torch.from_numpy(value[rows]) for value in inputs),
                                   torch.tensor(labels[rows],dtype=torch.float32)),
                      batch_size=64,shuffle=True,generator=generator)
    torch.manual_seed(seed+10000)
    ratio=float((labels[rows]==0).sum()/labels[rows].sum())
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio],device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,30)
    history=[];start=time.perf_counter()
    for epoch in range(30):
        model.train();total=0.
        for sequence,statistics,target in loader:
            if time.perf_counter()-start>900: raise TimeoutError("Quality fit exceeded 15 minutes")
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(sequence.to(device),statistics.to(device)),target.to(device))
            if not torch.isfinite(loss): raise ValueError("Non-finite quality training loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach())*len(target)
        schedule.step();history.append(dict(epoch=epoch+1,loss=total/len(rows)));heartbeat(epoch+1,total/len(rows))
    model.eval()
    return model,history,time.perf_counter()-start


def aggregate(out):
    runs=[path.parent for path in sorted((out/"runs").glob("*/complete.json"))]
    frame=pd.concat([pd.read_csv(path/"metrics.csv") for path in runs],ignore_index=True)
    frame.to_csv(out/"metrics.csv",index=False)
    pd.concat([pd.read_csv(path/"predictions.csv") for path in runs],ignore_index=True).to_csv(out/"predictions.csv",index=False)
    fields=["recall","fpr","average_precision","pauc_01","f0_5"]
    summary=frame.groupby(["mode","policy","budget"])[fields].agg(["mean","std"])
    summary.columns=["_".join(column) for column in summary.columns];summary.to_csv(out/"summary.csv")
    current=frame[frame.policy.eq("nominal_quantile") & frame.budget.eq(.01)]
    means=current.groupby("mode")[fields].mean()
    comparison=[]
    for control in ("original","capacity_control"):
        delta=means.loc["quality"]-means.loc[control]
        by_fold=current.groupby(["fold","mode"]).pauc_01.mean().unstack()
        wins=int((by_fold.quality>by_fold[control]).sum())
        okay=bool(delta.pauc_01>=.005 and delta.recall>=.01 and delta.fpr<=.0025
                  and delta.average_precision>=-.003 and wins>=2)
        comparison.append(dict(control=control,pauc_gain=float(delta.pauc_01),recall_gain=float(delta.recall),
                               fpr_change=float(delta.fpr),ap_change=float(delta.average_precision),
                               pauc_fold_wins=wins,eligible_for_followup=okay))
    pd.DataFrame(comparison).to_csv(out/"candidate_checks.csv",index=False)
    write_json(out/"assessment.json",dict(scope="Official training only; same outer/inner folds as structural pilot",
                fits=len(runs),features=QUALITY_FEATURES,criteria=comparison,
                nominated=all(row["eligible_for_followup"] for row in comparison),deployed=False,
                note="Observed zeros are features, not assumed gaps or faults. Exploratory CV; not a new external test."))
    print(means.round(4).to_string());print(pd.DataFrame(comparison).round(4).to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--out",type=type(ROOT),default=ROOT/"outputs/quality_pilot")
    args=parser.parse_args()
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    args.out.mkdir(parents=True,exist_ok=True)
    plan=dict(schema=1,modes=MODES,fold_seed=20261121,inner_split_seed="900+fold",seeds=[42,43,44],epochs=30,
              device=args.device,features=QUALITY_FEATURES,feature_labels_used=False,dataset_md5=FILES,
              preprocessing="Original 18 statistics transformed on fitting rows; quality columns separately transformed on fitting rows only.",
              controls="original=18 features; capacity_control=18 + 14 constant zeros; quality=18 + 14 observed descriptors",
              training=dict(length=128,lr=.001,dropout=.2,weight_decay=.0001,gradient_clip=5.,batch_size=64,
                            objective="fit-class-ratio weighted BCE",scheduler="cosine",checkpoint="epoch 30; no evaluation-based stopping"),
              promotion_rule=dict(pauc_gain_min=.005,recall_gain_min=.01,fpr_increase_max=.0025,
                                  ap_decrease_max=.003,fold_wins_min=2,comparison="Must pass against both controls"),
              source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                             ["quality_pilot.py","quality_features.py","improvement_pilot.py","mstf.py","sequences.py","preprocessing.py"]})
    plan_path=args.out/"plan.json"
    if plan_path.exists():
        old=json.loads(plan_path.read_text(encoding="utf-8"));old.pop("created_utc",None)
        if old!=json.loads(json.dumps(plan)): raise ValueError("Quality protocol changed; use a new output directory")
    else: write_json(plan_path,dict(plan,created_utc=datetime.now(timezone.utc).isoformat()))
    features,raw=load_opssat();features=features[features.train.eq(1)];raw=raw[raw.segment.isin(features.index)]
    quality=extract_quality(features,raw);quality.to_csv(args.out/"observed_descriptors.csv")
    assignments=[]
    for fold,(training,evaluation) in enumerate(StratifiedKFold(3,shuffle=True,random_state=20261121).split(features,features.anomaly)):
        fit,cal=train_test_split(features.iloc[training],test_size=.25,stratify=features.iloc[training].anomaly,random_state=900+fold)
        val=features.iloc[evaluation]
        for name,part in (("fit",fit),("calibration",cal),("validation",val)):
            assignments.append(part[["channel","anomaly"]].assign(fold=fold,split=name))
        sequence,statistics=SegmentPreprocessor(128).fit(fit,raw).transform(features,raw)
        transform=QuantileTransformer(n_quantiles=min(256,len(fit)),output_distribution="normal",random_state=42)
        transform.fit(quality.loc[fit.index].to_numpy())
        extra=transform.transform(quality.to_numpy()).astype(np.float32)
        arrays={"original":statistics,"capacity_control":np.concatenate([statistics,np.zeros_like(extra)],axis=1),
                "quality":np.concatenate([statistics,extra],axis=1)}
        fit_rows=features.index.get_indexer(fit.index);cal_rows=features.index.get_indexer(cal.index);val_rows=features.index.get_indexer(val.index)
        for seed in (42,43,44):
            for mode in MODES:
                directory=args.out/"runs"/f"fold{fold}_{mode}_{seed}"
                if (directory/"complete.json").exists(): continue
                directory.mkdir(parents=True,exist_ok=True)
                def heartbeat(epoch,loss):
                    write_json(args.out/"progress.json",dict(run=directory.name,epoch=epoch,epochs=30,
                               loss=loss,heartbeat_utc=datetime.now(timezone.utc).isoformat()))
                heartbeat(0,None);inputs=(sequence,arrays[mode])
                model,history,duration=train(inputs,features.anomaly.to_numpy(),fit_rows,seed,args.device,heartbeat)
                torch.save({key:value.detach().cpu() for key,value in model.state_dict().items()},directory/"weights.pt")
                cal_scores=scores(model,inputs,cal_rows,args.device);val_scores=scores(model,inputs,val_rows,args.device)
                cal[["channel","anomaly"]].assign(score=cal_scores).to_csv(directory/"calibration_scores.csv")
                rows=[];predictions=[]
                for budget in (.01,.05):
                    for policy,function in (("f05_constrained",threshold_for_fpr),("nominal_quantile",nominal_threshold)):
                        threshold=function(cal.anomaly.to_numpy(),cal_scores,budget)
                        rows.append(dict(mode=mode,seed=seed,fold=fold,budget=budget,policy=policy,
                            calibration_fpr=float((cal_scores[cal.anomaly.eq(0)]>threshold).mean()),
                            pauc_01=roc_auc_score(val.anomaly,val_scores,max_fpr=.01),
                            parameters=sum(p.numel() for p in model.parameters()),training_seconds=duration,
                            **metrics(val.anomaly.to_numpy(),val_scores,threshold)))
                        predictions.append(val[["channel","anomaly"]].assign(mode=mode,seed=seed,fold=fold,
                                           budget=budget,policy=policy,score=val_scores,alert=(val_scores>threshold).astype(int)))
                pd.DataFrame(rows).to_csv(directory/"metrics.csv",index=False)
                pd.concat(predictions).to_csv(directory/"predictions.csv",index_label="segment")
                pd.DataFrame(history).to_csv(directory/"training_loss.csv",index=False)
                write_json(directory/"complete.json",dict(fold=fold,seed=seed,mode=mode,seconds=duration))
                print(f"fold={fold} seed={seed} {mode:<17} AP={rows[0]['average_precision']:.4f} pAUC01={rows[0]['pauc_01']:.4f} recall={rows[1]['recall']:.4f} FPR={rows[1]['fpr']:.4f}",flush=True)
                del model
                if args.device=="cuda":torch.cuda.empty_cache()
    pd.concat(assignments).to_csv(args.out/"fold_assignments.csv",index_label="segment")
    aggregate(args.out)
    write_json(args.out/"progress.json",dict(status="complete",heartbeat_utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":main()
