"""Run saved-model inference on the official test split; no training or fitting.

PyCharm: open this file and click Run. No script arguments are required.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from baselines import metrics
from opssat import ROOT, load_opssat
from predict import ARTIFACT, load_model, predict_segments


# Use the already saved threshold for this calibration budget.
CALIBRATION_BUDGET = 0.05
OUTPUT = ROOT / "outputs" / "direct_test"


def main():
    torch.set_num_threads(3)
    started = time.perf_counter()
    print("MSTF-AD 已训练模型测试", flush=True)
    print("模式：CPU 推理；使用已有权重、预处理和阈值，不训练、不重新校准。", flush=True)
    print("正在校验模型与数据文件……", flush=True)
    bundle = load_model()
    features, raw = load_opssat()
    test = features.loc[features["train"].eq(0)].copy()
    points = raw.loc[raw["segment"].isin(test.index)]
    print(f"官方测试集：{len(test)} 段，其中正常 {int(test.anomaly.eq(0).sum())} 段，"
          f"异常 {int(test.anomaly.eq(1).sum())} 段。", flush=True)

    inference_started = time.perf_counter()
    predictions = predict_segments(bundle, test, points, CALIBRATION_BUDGET)
    inference_seconds = time.perf_counter() - inference_started
    threshold = float(bundle[2]["thresholds"][str(CALIBRATION_BUDGET)])
    values = metrics(test["anomaly"].to_numpy(), predictions["score"].to_numpy(), threshold)
    values = {key: value.item() if isinstance(value, np.generic) else value
              for key, value in values.items()}
    results = test[["channel", "anomaly"]].join(predictions[["score", "threshold", "alert"]])
    results["correct"] = results["anomaly"].eq(results["alert"])
    saved = pd.read_csv(ARTIFACT / "test_predictions.csv").set_index("segment")
    aligned = saved.reindex(results.index)
    maximum_score_difference = float(np.abs(results.score - aligned.score).max())
    consistent = bool(set(saved.index) == set(results.index) and
                      np.allclose(results.score, aligned.score, rtol=0, atol=1e-5))

    print("\n本次实际推理结果", flush=True)
    print(f"校准预算：{CALIBRATION_BUDGET:.0%}；保存的 logit 阈值：{threshold:.6f}")
    print(f"准确率：{values['accuracy']:.2%}")
    print(f"精确率：{values['precision']:.2%}")
    print(f"异常召回率：{values['recall']:.2%}")
    print(f"正常误报率：{values['fpr']:.2%}")
    print(f"F1：{values['f1']:.4f}；AP：{values['average_precision']:.4f}；ROC-AUC：{values['roc_auc']:.4f}")
    print(f"正确检出异常 TP：{values['tp']}；漏报 FN：{values['fn']}")
    print(f"正确识别正常 TN：{values['tn']}；误报 FP：{values['fp']}")
    print(f"预处理及批量推理耗时：{inference_seconds:.3f} 秒")
    print(f"与当前模型已保存预测核对：{'通过' if consistent else '存在差异'}；"
          f"最大分数差 {maximum_score_difference:.3g}")
    print("\n前 10 个测试片段（anomaly 为真实标签，alert 为模型判定；1=异常/告警，0=正常/不告警）：")
    print(results.head(10).to_string(float_format=lambda value: f"{value:.6f}"))
    errors = results.loc[~results["correct"]]
    print(f"\n误报、漏报片段，共 {len(errors)} 个：")
    print(errors.to_string(float_format=lambda value: f"{value:.6f}") if len(errors) else "无")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "test_predictions.csv", encoding="utf-8-sig")
    summary = dict(model="mstf", seed=bundle[2]["seed"], device="cpu",
                   training_performed=False, preprocessing_refitted=False,
                   budget=CALIBRATION_BUDGET, metrics=values,
                   saved_predictions_consistent=consistent,
                   max_saved_score_difference=maximum_score_difference,
                   preprocessing_and_inference_seconds=inference_seconds,
                   total_seconds=time.perf_counter()-started,
                   scope="Re-evaluation of the existing exported model on the existing official test split; not a new independent experiment.")
    (OUTPUT / "test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n测试完成，逐段结果和汇总保存到：{OUTPUT}")
    print("前端展示另行运行 launch_demo.py。本次测试不会改写演示模型或页面已有实验记录。")
    return 0 if consistent else 1


if __name__ == "__main__":
    raise SystemExit(main())
