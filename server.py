"""Local telemetry dashboard: verified data, CPU inference and archived experiments."""

import argparse
import json
import logging
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import torch

from opssat import FEATURES, ROOT, load_opssat
from predict import ARTIFACT, load_model, predict_segments
from explanations import ExplanationEngine
from imports import ImportEngine, MAX_BYTES
from research_archive import research, research_csv


MODEL_NAMES = {
    "global_std": "全局标准差", "logistic_regression": "逻辑回归",
    "random_forest": "随机森林", "rbf_svm": "RBF-SVM", "isolation_forest": "Isolation Forest",
    "statistics": "仅统计分支", "temporal": "仅时序分支", "concat": "双分支拼接",
    "single_scale": "单尺度门控", "mstf": "MSTF-AD", "mstf_unweighted": "MSTF-AD · 普通 BCE",
    "xgboost": "XGBoost", "cnn": "1D-CNN", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
}
INDEPENDENT_BASELINES = {"logistic_regression", "random_forest", "rbf_svm", "isolation_forest",
                         "xgboost", "cnn", "lstm", "tcn", "transformer"}
SENSITIVITY_FACTORS = {"length": "序列长度", "learning_rate": "学习率", "dropout": "Dropout", "positive_weight": "正样本权重"}
POLICY_NAMES = {"fixed": "固定阈值", "rolling_quantile": "滚动分位数",
                "rolling_median_shift": "滚动中位数平移"}
STAGES = {"test": "mstf_test", "validation": "mstf"}
OPSSAT_BUDGETS = (.01, .05, .1)
ESA_BUDGETS = (.001, .005, .01)
SCOPES = ("group",) + tuple(f"channel_{n}" for n in range(41, 47))
ESA_MODELS = ("global_std", "logistic_regression", "random_forest", "mstf")


def records(frame):
    """Use JSON null for missing metrics and native types for NumPy scalars."""
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))


def choice(params, key, default, allowed, cast=str):
    try:
        value = cast(params.get(key, default))
    except (ValueError, TypeError) as error:
        raise ValueError(f"参数 {key} 的格式不正确") from error
    if value not in allowed:
        raise ValueError(f"参数 {key} 不在支持的选项中")
    return value


class TelemetryService:
    def __init__(self):
        torch.set_num_threads(3)
        self.features, self.raw = load_opssat()
        self.bundle = load_model()
        self.manifest = self.bundle[2]
        self.inference_lock = threading.Lock()
        self.importer = ImportEngine(self.bundle)
        fit_ids = pd.read_csv(ARTIFACT / "development_split.csv")
        self.explainer = ExplanationEngine(self.bundle, self.features, self.raw,
                                          fit_ids.loc[fit_ids.split.eq("fit"), "segment"])
        self.test = self.features[self.features["train"].eq(0)]
        self.recorded = pd.read_csv(ARTIFACT / "test_predictions.csv").set_index("segment")
        if set(self.recorded.index) != set(self.test.index):
            raise ValueError("演示模型预测与官方测试片段不匹配")
        self.experiments = {stage: pd.read_csv(ROOT / "outputs" / directory / "metrics.csv")
                            for stage, directory in STAGES.items()}
        self.extension = ROOT / "outputs" / "extended"
        for stage in STAGES:
            extended = self.extension / stage / "metrics.csv"
            if extended.exists():
                additional = pd.read_csv(extended)
                additional = additional[additional.model.isin(INDEPENDENT_BASELINES)]
                if set(additional.model) & set(self.experiments[stage].model):
                    raise ValueError("扩展实验与原始实验存在重复模型，不能混合统计")
                self.experiments[stage] = pd.concat([self.experiments[stage], additional], ignore_index=True)
        sensitivity = self.extension / "sensitivity_metrics.csv"
        thresholds = self.extension / "threshold_metrics.csv"
        self.sensitivity_metrics = pd.read_csv(sensitivity) if sensitivity.exists() else pd.DataFrame()
        self.threshold_metrics = pd.read_csv(thresholds) if thresholds.exists() else pd.DataFrame()
        self.esa_metrics, self.esa_events = {}, {}
        directory = ROOT / "outputs" / "esa_rolling"
        for scope in SCOPES:
            self.esa_metrics[scope] = pd.read_csv(
                directory / "group_policy_metrics.csv" if scope == "group"
                else directory / scope / "policy_metrics.csv")
            self.esa_events[scope] = pd.read_csv(
                directory / "unique_events.csv" if scope == "group"
                else directory / scope / "event_predictions.csv")

    def segment_id(self, params):
        try:
            segment = int(params.get("id", "13"))
        except ValueError as error:
            raise ValueError("片段编号必须是整数") from error
        if segment not in self.test.index:
            raise ValueError("请选择官方测试集中的片段")
        return segment

    def segments(self, params):
        budget = choice(params, "budget", .05, OPSSAT_BUDGETS, float)
        channel = choice(params, "channel", "all", ["all"] + sorted(self.test.channel.unique()))
        category = choice(params, "category", "all", ("all", "normal", "anomaly", "fp", "fn"))
        frame = self.test
        if channel != "all":
            frame = frame[frame.channel.eq(channel)]
        if category in {"normal", "anomaly"}:
            frame = frame[frame.anomaly.eq(int(category == "anomaly"))]
        if category in {"fp", "fn"}:
            alert = self.recorded.score.gt(self.manifest["thresholds"][str(budget)])
            mask = (alert & self.recorded.anomaly.eq(0) if category == "fp"
                    else ~alert & self.recorded.anomaly.eq(1))
            frame = frame[frame.index.isin(self.recorded.index[mask])]
        return {"total": len(self.test), "count": len(frame),
                "segments": records(frame[["channel", "anomaly", "len", "sampling"]].reset_index())}

    def diagnosis(self, params):
        segment = self.segment_id(params)
        budget = choice(params, "budget", .05, OPSSAT_BUDGETS, float)
        points = self.raw[self.raw.segment.eq(segment)]
        started = time.perf_counter()
        with self.inference_lock:
            result = predict_segments(self.bundle, self.features.loc[[segment]], points, budget).iloc[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        metadata = self.features.loc[segment]
        elapsed = (points.timestamp - points.timestamp.iloc[0]).dt.total_seconds()
        return {
            "segment": segment, "channel": str(metadata.channel), "anomaly": int(metadata.anomaly),
            "sampling": float(metadata.sampling), "duration": float(elapsed.iloc[-1]),
            "points": [[float(t), float(v)] for t, v in zip(elapsed, points.value)],
            "score": float(result.score), "threshold": float(result.threshold),
            "alert": int(result.alert), "budget": budget, "inference_ms": round(elapsed_ms, 2),
            "inferred_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "features": {name: float(metadata[name]) for name in FEATURES},
            "settings": {key: self.manifest[key] for key in
                         ("variant", "seed", "length", "epochs", "n_fit", "n_calibration", "score_type")},
        }

    def model_rows(self, params):
        stage = choice(params, "stage", "test", STAGES)
        budget = choice(params, "budget", .05, OPSSAT_BUDGETS, float)
        frame = self.experiments[stage]
        allowed = sorted(frame.model.unique())
        selected = params.get("models")
        models = allowed if selected is None else selected.split(",") if selected else []
        if set(models) - set(allowed):
            raise ValueError("所选模型不属于当前评价划分")
        return stage, budget, frame[frame.budget.eq(budget) & frame.model.isin(models)].copy()

    def explanation(self, params):
        segment = self.segment_id(params)
        budget = choice(params, "budget", .05, OPSSAT_BUDGETS, float)
        with self.inference_lock:
            result = self.explainer.explain(segment)
        return dict(result, budget=budget, threshold=self.manifest["thresholds"][str(budget)])

    def import_csv(self, payload):
        with self.inference_lock:
            return self.importer.predict(payload)

    def models(self, params):
        stage, budget, frame = self.model_rows(params)
        summaries = []
        for model, rows in frame.groupby("model", sort=False):
            summary = {"model": model, "runs": len(rows), "n_segments": int(rows.n_segments.iloc[0])}
            for field in ("fpr", "recall", "average_precision", "f0_5"):
                summary[field] = float(rows[field].mean())
                summary[field + "_std"] = float(rows[field].std()) if len(rows) > 1 else 0.0
            summaries.append(summary)
        return {"stage": stage, "budget": budget, "models": summaries, "runs": records(frame),
                "independent_baselines": sum(row["model"] in INDEPENDENT_BASELINES for row in summaries)}

    def sensitivity(self, params):
        factor = choice(params, "factor", "length", SENSITIVITY_FACTORS)
        budget = choice(params, "budget", .05, OPSSAT_BUDGETS, float)
        if self.sensitivity_metrics.empty:
            return {"available": False, "factor": factor, "budget": budget, "settings": [], "runs": [], "thresholds": []}
        frame = self.sensitivity_metrics
        selected = frame[frame.budget.eq(budget) & (frame.factor.eq(factor) | frame.factor.eq("reference"))].copy()
        summaries = []
        for name, rows in selected.groupby("configuration", sort=False):
            row = {"configuration": name, "value": float(rows[factor].iloc[0]), "reference": name == "reference",
                   "runs": len(rows)}
            for field in ("fpr", "recall", "average_precision", "f0_5"):
                row[field] = float(rows[field].mean())
                row[field + "_std"] = float(rows[field].std())
            summaries.append(row)
        thresholds = []
        if not self.threshold_metrics.empty:
            for policy, rows in self.threshold_metrics.groupby("policy", sort=False):
                row = {"policy": policy, "runs": len(rows)}
                for field in ("calibration_fpr", "fpr", "recall", "f0_5"):
                    row[field] = float(rows[field].mean())
                thresholds.append(row)
        return {"available": True, "factor": factor, "budget": budget,
                "settings": sorted(summaries, key=lambda row: row["value"]),
                "runs": records(selected), "thresholds": thresholds,
                "note": "仅开发验证集；每次只改变一个参数，三次训练。固定拟合、校准与验证划分，不以官方测试集选参。"}

    def alert_rows(self, params):
        scope = choice(params, "scope", "group", SCOPES)
        budget = choice(params, "budget", .001, ESA_BUDGETS, float)
        model = choice(params, "model", "global_std", ESA_MODELS)
        metrics = self.esa_metrics[scope]
        events = self.esa_events[scope]
        return (scope, budget, model,
                metrics[metrics.budget.eq(budget) & metrics.model.eq(model)].copy(),
                events[events.budget.eq(budget) & events.model.eq(model)].copy())

    def alerts(self, params):
        scope, budget, model, frame, events = self.alert_rows(params)
        if scope == "group":
            renamed = frame
            detected = "detected_anywhere"
        else:
            renamed = frame.rename(columns={"false_episodes_per_valid_day": "false_episodes_per_channel_day",
                                            "anomaly_hit": "anomaly_hit_anywhere", "rare_hit": "rare_hit_anywhere"})
            detected = "detected"
        event_rows = []
        for (category, event), rows in events.groupby(["category", "event_id"], sort=True):
            event_rows.append({"category": category, "event_id": event,
                               **{str(row.policy): bool(row[detected]) for _, row in rows.iterrows()}})
        return {"scope": scope, "budget": budget, "model": model,
                "policies": records(renamed), "events": event_rows,
                "note": ("唯一事件按 ID 去重，任一标注通道检出即计一次。" if scope == "group"
                         else "当前通道独立训练，事件按该通道标注匹配。")}

    def bootstrap(self):
        coverage = self.features.groupby(["channel", "anomaly"]).size().unstack(fill_value=0)
        alerts = self.alerts({})["policies"]
        rolling = next(row for row in alerts if row["policy"] == "rolling_quantile")
        return {"overview": {"segments": len(self.features), "channels": int(rolling["channels"]),
                             "windows": int(rolling["valid_windows"]),
                             "coverage": [{"channel": channel, "normal": int(row[0]), "anomaly": int(row[1])}
                                          for channel, row in coverage.iterrows()]},
                "samples": {"13": self.diagnosis({"id": "13"})}, "alerts": alerts,
                "metadata": {"channels": sorted(self.test.channel.unique()), "test_count": len(self.test),
                             "model_names": MODEL_NAMES, "policy_names": POLICY_NAMES,
                             "models": {stage: sorted(frame.model.unique()) for stage, frame in self.experiments.items()},
                             "thresholds": self.manifest["thresholds"], "esa_models": list(ESA_MODELS),
                             "model_seed": self.manifest["seed"]}}

    def download(self, params):
        kind = choice(params, "kind", "segment", ("segment", "models", "alerts", "events", "catalog", "sensitivity", "thresholds", "explanation_features", "explanation_timeline", "import", "import_example", "research"))
        if kind == "research":
            return research_csv(params)
        if kind == "import":
            with self.inference_lock:
                return "imported_detection.csv", self.importer.download(params.get("id", ""))
        if kind == "import_example":
            frame = self.raw[self.raw.segment.eq(13)][["timestamp", "value"]]
            return "CADC0872_sampling_1s_example.csv", frame.to_csv(index=False).encode("utf-8-sig")
        if kind == "segment":
            result = self.diagnosis(params)
            frame = self.raw[self.raw.segment.eq(result["segment"])].copy()
            frame["predicted_alert"] = result["alert"]
            frame["model_score"] = result["score"]
            frame["threshold"] = result["threshold"]
            frame["calibration_budget"] = result["budget"]
            filename = f"segment_{result['segment']}.csv"
        elif kind in {"explanation_features", "explanation_timeline"}:
            result = self.explanation(params)
            frame = pd.DataFrame(result["features" if kind == "explanation_features" else "timeline"])
            for name in ("segment", "channel", "method", "score", "reference_score", "score_difference", "attribution_sum", "residual", "integration_steps", "converged", "threshold", "budget"):
                frame[name] = result[name]
            frame["reference_segment"] = result["reference"]["segment"]
            filename = f"segment_{result['segment']}_{kind}.csv"
        elif kind == "models":
            stage, budget, frame = self.model_rows(params)
            filename = f"opssat_{stage}_{budget:g}.csv"
        elif kind in {"alerts", "events"}:
            scope, budget, model, metrics, events = self.alert_rows(params)
            frame = metrics if kind == "alerts" else events
            filename = f"esa_{scope}_{model}_{budget:g}_{kind}.csv"
        elif kind == "sensitivity":
            data = self.sensitivity(params)
            frame = pd.DataFrame(data["runs"])
            filename = f"sensitivity_{data['factor']}_{data['budget']:g}.csv"
        elif kind == "thresholds":
            frame = self.threshold_metrics
            filename = "threshold_validation.csv"
        else:
            catalog = self.segments(params)["segments"]
            frame = pd.DataFrame(catalog, columns=["segment", "channel", "anomaly", "len", "sampling"])
            filename = "filtered_test_segments.csv"
        return filename, frame.to_csv(index=False).encode("utf-8-sig")


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, service):
        self.service = service
        super().__init__(address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            if urlsplit("//" + self.headers.get("Host", "")).hostname not in {"127.0.0.1", "localhost"}:
                self.send_json({"error": "请通过本机地址打开系统"}, 403)
                return
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.send_json({"error": "请从本机系统页面发起检测"}, 403)
                return
            if self.path != "/api/import":
                self.send_json({"error": "未找到该操作"}, 404)
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("请使用页面的 CSV 导入功能。")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BYTES + 65536:
                self.send_json({"error": "文件过大或请求为空；CSV 限制为 1 MB。"}, 413)
                return
            self.connection.settimeout(15)
            raw_body = self.rfile.read(length)
            if len(raw_body) != length:
                raise ValueError("文件传输不完整，请重试。")
            payload = json.loads(raw_body.decode("utf-8"))
            self.send_json(self.server.service.import_csv(payload))
        except (ValueError, UnicodeError) as error:
            self.send_json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass
        except Exception:
            logging.exception("Import detection failed")
            self.send_json({"error": "检测失败，请检查数据格式或启动窗口详情。"}, 500)

    def send_bytes(self, data, content_type, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                        "application/json; charset=utf-8", status)

    def do_GET(self):
        try:
            if urlsplit("//" + self.headers.get("Host", "")).hostname not in {"127.0.0.1", "localhost"}:
                self.send_json({"error": "请通过本机地址打开系统"}, 403)
                return
            url = urlsplit(self.path)
            params = {key: value[-1] for key, value in parse_qs(url.query, keep_blank_values=True).items()}
            service = self.server.service
            api = {"/api/bootstrap": service.bootstrap, "/api/segments": lambda: service.segments(params),
                   "/api/diagnosis": lambda: service.diagnosis(params), "/api/models": lambda: service.models(params),
                   "/api/explanation": lambda: service.explanation(params),
                   "/api/research": lambda: research(params),
                   "/api/alerts": lambda: service.alerts(params), "/api/sensitivity": lambda: service.sensitivity(params),
                   "/api/health": lambda: {"status": "ready", "test_segments": len(service.test)}}
            if url.path in api:
                self.send_json(api[url.path]())
            elif url.path == "/api/download":
                filename, data = service.download(params)
                self.send_bytes(data, "text/csv; charset=utf-8", filename=filename)
            else:
                # Only public UI assets are served. Model weights and source datasets stay local.
                public = {"/": ROOT / "web/index.html", "/index.html": ROOT / "web/index.html",
                          "/theme.css": ROOT / "web/theme.css", "/dashboard.js": ROOT / "web/dashboard.js",
                          "/explanations.css": ROOT / "web/explanations.css",
                          "/workflow.css": ROOT / "web/workflow.css", "/workflow.js": ROOT / "web/workflow.js",
                          "/materials/comparison": ROOT / "docs/published_comparison.html",
                          "/materials/defense": ROOT / "docs/defense_guide.html",
                          "/assets/Geist.ttf": ROOT / "assets/Geist.ttf",
                          "/assets/Geist-OFL.txt": ROOT / "assets/Geist-OFL.txt"}
                path = public.get(url.path)
                if path is None:
                    self.send_json({"error": "没有找到这个页面或文件"}, 404)
                    return
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                if path.suffix in {".html", ".css", ".js"}:
                    mime += "; charset=utf-8"
                self.send_bytes(path.read_bytes(), mime)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            logging.exception("Dashboard request failed")
            self.send_json({"error": "数据或模型加载失败，请查看启动窗口中的错误详情"}, 500)

    def log_message(self, format, *args):
        logging.info("%s %s", self.address_string(), format % args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("Loading verified telemetry and exported MSTF-AD model...")
    service = TelemetryService()
    with DashboardServer(("127.0.0.1", args.port), service) as server:
        logging.info("Telemetry Lab ready: http://127.0.0.1:%s", server.server_port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logging.info("Stopped.")


if __name__ == "__main__":
    main()
