"""Check and summarize supplementary experiments without selecting on test scores."""
"""	汇总补充实验，分析模型差异、绘制图表等"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from opssat import ROOT


BASELINES = ["logistic_regression","rbf_svm","random_forest","isolation_forest",
             "xgboost","cnn","lstm","tcn","transformer"]
NAMES = {"logistic_regression":"Logistic regression","rbf_svm":"RBF-SVM","random_forest":"Random forest",
         "isolation_forest":"Isolation Forest","xgboost":"XGBoost","cnn":"1D-CNN","lstm":"LSTM",
         "tcn":"TCN","transformer":"Transformer","mstf":"MSTF-AD"}


def paired_effects(predictions, out):
    pivot = predictions.pivot(index=["segment","channel","anomaly","seed"],columns="model",values="alert")
    rng = np.random.default_rng(20261121)
    rows = []
    for baseline in BASELINES:
        pair = pivot[["mstf",baseline]].dropna()
        difference = (pair.mstf - pair[baseline]).groupby(level=["segment","channel","anomaly"]).mean()
        for label,metric in ((0,"fpr"),(1,"recall")):
            selected=difference.xs(label,level="anomaly")
            draws=np.zeros(4000)
            for _,block in selected.groupby(level="channel"):
                draws += rng.choice(block.to_numpy(),size=(4000,len(block)),replace=True).sum(1)
            low,high=np.quantile(draws/len(selected),[.025,.975])
            rows.append({"baseline":baseline,"metric":metric,"difference_mstf_minus_baseline":selected.mean(),
                         "bootstrap_95_low":low,"bootstrap_95_high":high,"segments":len(selected),
                         "interpretation":"Conditional on fixed trained models; resample segments within channel/class. Training seeds are averaged per segment, not independent test samples."})
    pd.DataFrame(rows).to_csv(out / "paired_effects.csv",index=False)


def main():
    out=ROOT / "outputs/extended"
    if json.loads((out / "progress.json").read_text(encoding="utf-8")).get("status") != "complete":
        raise ValueError("Supplementary experiments have not completed")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#344b5e","text.color":"#263f50"})
    combined=[]
    for stage,directory in (("validation","mstf"),("test","mstf_test")):
        frame=pd.concat([pd.read_csv(ROOT/"outputs"/directory/"metrics.csv"),pd.read_csv(out/stage/"metrics.csv")],ignore_index=True)
        frame.to_csv(out/stage/"combined_metrics.csv",index=False)
        current=frame[frame.budget.eq(.05) & frame.model.isin(BASELINES+["mstf"])]
        assert current.groupby("model").size().eq(3).all()
        summary=current.groupby("model")[["fpr","recall","average_precision","f0_5"]].agg(["mean","std"])
        summary.columns=["_".join(key) for key in summary.columns]
        summary.to_csv(out/stage/"independent_comparison.csv")
        combined.append(summary.assign(stage=stage).reset_index())
    report=pd.concat(combined,ignore_index=True)
    test=report[report.stage.eq("test")].set_index("model").reindex(BASELINES+["mstf"])
    fig,axes=plt.subplots(1,3,figsize=(13,5.3),layout="constrained",sharey=True)
    y=np.arange(len(test))
    for axis,field,title,color in zip(axes,("recall","fpr","average_precision"),("Anomaly recall","False-positive rate","Average precision"),("#397c92","#b8815c","#4c9183")):
        scale=1 if field=="average_precision" else 100
        axis.barh(y,scale*test[field+"_mean"],xerr=scale*test[field+"_std"],color=color,alpha=.85,height=.55,capsize=2)
        axis.set_yticks(y,[NAMES[name] for name in test.index]);axis.invert_yaxis()
        axis.set(xlabel=title + (" (%)" if scale==100 else ""));axis.grid(axis="x",alpha=.15);axis.set_axisbelow(True)
    fig.suptitle("Official test / 3 seeds / 5% calibration budget / error bars: standard deviation")
    fig.savefig(out/"independent_comparison.png",dpi=180);plt.close(fig)

    old=pd.read_csv(ROOT/"outputs/mstf_test/predictions.csv")
    new=pd.read_csv(out/"test/predictions.csv")
    predictions=pd.concat([old[old.model.isin(BASELINES+["mstf"])],new],ignore_index=True)
    predictions=predictions[predictions.budget.eq(.05)]
    if predictions.duplicated(["model","seed","segment"]).any(): raise ValueError("Duplicated predictions")
    paired_effects(predictions,out)

    fig,axis=plt.subplots(figsize=(8.5,6),layout="constrained")
    for model in ("random_forest","xgboost","cnn","tcn","transformer","mstf"):
        # Display a named seed rather than averaging or selecting the best PR curve.
        selected=predictions[predictions.model.eq(model) & predictions.seed.eq(42)]
        precision,recall,_=precision_recall_curve(selected.anomaly,selected.score)
        axis.step(recall,precision,where="post",linewidth=1.5,label=NAMES[model])
    axis.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.03),title="Official test PR curves / seed 42 / score rankings")
    axis.grid(alpha=.15);axis.legend(frameon=False)
    fig.savefig(out/"precision_recall.png",dpi=180);plt.close(fig)

    costs=[]
    fig,axis=plt.subplots(figsize=(8.5,5),layout="constrained")
    for model in ("cnn","lstm","tcn","transformer","mstf"):
        losses=[]
        for path in sorted((out/"runs").glob(f"{model}_reference_*/complete.json")):
            metadata=json.loads(path.read_text(encoding="utf-8"))
            costs.append({"model":model,"seed":metadata["seed"],"parameters":metadata["parameters"],"training_seconds":metadata["training_seconds"]})
            history=pd.read_csv(path.parent/"training_loss.csv")
            losses.append(history.loss.to_numpy())
        values=np.stack(losses);x=np.arange(1,values.shape[1]+1)
        mean=values.mean(0);std=values.std(0,ddof=1)
        line,=axis.plot(x,mean,label=NAMES[model],linewidth=1.5)
        axis.fill_between(x,mean-std,mean+std,color=line.get_color(),alpha=.1)
    axis.set(xlabel="Epoch",ylabel="Weighted BCE on fitting data",title="Supplementary training histories / mean ± SD across 3 seeds")
    axis.legend(frameon=False);axis.grid(alpha=.15)
    fig.savefig(out/"training_losses.png",dpi=180);plt.close(fig)
    pd.DataFrame(costs).to_csv(out/"training_costs.csv",index=False)
    manifest={"completed_runs":len(list((out/"runs").glob("*/complete.json"))),
              "hardware":{"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                          "torch_cuda":torch.version.cuda},
              "independent_baselines":9,"main_model":"mstf","sensitivity_configurations":11,
              "sensitivity_training_runs":33,"new_baseline_training_runs":15,
              "sensitivity_scope":"development validation only","report_written":False,
              "limitations":["Fixed compact baselines; not a reproduction of published paper settings or exhaustive hyperparameter optimization.",
                             "Neural models share representation, weighted BCE, 30 epochs and optimizer schedule, but parameter counts and wall time differ.",
                             "Sensitivity is one factor at a time and does not estimate interactions.",
                             "Test results are a supplementary comparison after the original test was already inspected; no untouched external test or new ESA runs are claimed.",
                             "Bootstrap intervals are exploratory, unadjusted for multiple comparisons, and conditional on the fixed models and dataset; they do not establish cross-mission generalization."]}
    (out/"analysis_checks.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(test[["recall_mean","fpr_mean","average_precision_mean"]].round(4).to_string())


if __name__=="__main__": main()
