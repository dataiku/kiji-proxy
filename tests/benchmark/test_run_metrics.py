"""Offline checks for the benchmark's scoring helpers (no Hub access, no model)."""

import json
from types import SimpleNamespace

from tests.benchmark import run
from tests.benchmark.run import (
    AnyLabelOverlapMetrics,
    RelaxedOverlapMetrics,
    drop_unscored,
)


def test_any_label_counts_a_mask_with_the_wrong_label():
    gold = [(0, 9, "NATIONALID"), (10, 14, "FIRSTNAME")]
    predicted = [(0, 9, "IDCARDNUM"), (20, 25, "SSN")]

    same_label = RelaxedOverlapMetrics()
    same_label.update(gold, predicted)
    assert sum(same_label.tp.values()) == 0

    any_label = AnyLabelOverlapMetrics()
    any_label.update(gold, predicted)
    summary = any_label.summary()
    assert summary["precision"] == 0.5
    assert summary["recall"] == 0.5
    assert summary["masked_share_per_gold_label"] == {
        "FIRSTNAME": 0.0,
        "NATIONALID": 1.0,
    }


def test_any_label_counts_one_mask_covering_two_gold_spans():
    metrics = AnyLabelOverlapMetrics()
    metrics.update([(0, 12, "FIRSTNAME"), (13, 19, "SURNAME")], [(0, 19, "PERSON")])
    assert sum(metrics.tp.values()) == 2
    assert sum(metrics.fp.values()) == 0


def test_any_label_counts_union_of_adjacent_or_overlapping_masks():
    metrics = AnyLabelOverlapMetrics()
    metrics.update(
        [(0, 19, "USERNAME")],
        [(0, 8, "FIRSTNAME"), (8, 19, "USERNAME"), (5, 10, "IDCARDNUM")],
    )
    assert sum(metrics.tp.values()) == 1
    assert sum(metrics.fp.values()) == 0


def test_any_label_does_not_count_partially_masked_spans():
    metrics = AnyLabelOverlapMetrics()
    metrics.update(
        [(0, 6, "SURNAME"), (8, 18, "USERNAME")],
        [(0, 1, "PERSON"), (8, 14, "FIRSTNAME"), (9, 15, "SURNAME")],
    )
    assert sum(metrics.tp.values()) == 0
    assert sum(metrics.fn.values()) == 2


def test_benchmark_scores_out_of_schema_masks_only_for_any_label(tmp_path, monkeypatch):
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        run.sys,
        "argv",
        [
            "benchmark",
            "--dataset",
            "nym-en",
            "--report",
            str(report_path),
        ],
    )
    monkeypatch.setattr(
        run,
        "load_german_samples",
        lambda *_: [
            {
                "text": "000000000 abc",
                "entities": [(0, 9, "NATIONALID")],
                "unscored": [(10, 13)],
            }
        ],
    )
    monkeypatch.setattr(
        run,
        "OnnxPIIModel",
        lambda *_, **__: SimpleNamespace(
            uses_crf=False,
            onnx_file="fake.onnx",
            predict=lambda _: [(0, 9, "IDCARDNUM"), (10, 13, "USERNAME")],
        ),
    )

    assert run.main() == 0
    report = json.loads(report_path.read_text())
    assert report["exact_span_f1"] == 0.0
    assert report["relaxed_overlap_f1"] == 0.0
    assert report["out_of_schema_predictions"] == {"IDCARDNUM": 1}
    assert report["predictions_on_unscored_spans"] == 1
    assert report["masked_any_label"]["f1"] == 1.0


def test_drop_unscored_removes_overlapping_predictions_only():
    predicted = [(11, 19, "SECURITYTOKEN"), (23, 27, "USERNAME"), (30, 33, "ZIP")]
    kept, dropped = drop_unscored(predicted, [(11, 19), (31, 36)])
    assert kept == [(23, 27, "USERNAME")]
    assert dropped == 2
    assert drop_unscored(predicted, []) == (predicted, 0)
