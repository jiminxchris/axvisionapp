from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from vision_app.ml import FEATURE_SPEC, extract_file_features

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "KolektorSDD"
ARTIFACTS = PROJECT_ROOT / "artifacts"
PUBLIC_SAMPLES = PROJECT_ROOT / "public" / "samples"
SEED = 20261204
SAMPLES_PER_CLASS = 2


def discover_rows() -> list[dict[str, Any]]:
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {DATA_ROOT}")
    rows = []
    issues = []
    for image_path in sorted(DATA_ROOT.rglob("*.jpg")):
        mask_path = image_path.with_name(f"{image_path.stem}_label.bmp")
        if not mask_path.is_file():
            issues.append(f"마스크 누락: {image_path}")
            continue
        try:
            with Image.open(mask_path) as mask:
                mask.load()
                pixels = np.asarray(mask)
        except (OSError, ValueError) as exc:
            issues.append(f"마스크를 읽지 못함: {mask_path}: {exc}")
            continue
        if pixels.size == 0:
            issues.append(f"마스크가 비어 있음: {mask_path}")
            continue
        label = int(bool(np.any(pixels > 0)))
        rows.append(
            {
                "image_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "mask_path": mask_path.relative_to(PROJECT_ROOT).as_posix(),
                "label": label,
                "group": image_path.parent.name,
            }
        )
    if issues:
        raise ValueError("데이터 검증 실패:\n" + "\n".join(issues[:20]))
    if not rows:
        raise ValueError(f"JPG 파일이 없습니다: {DATA_ROOT}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_group_splits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = np.asarray([row["group"] for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    unique_groups = np.unique(groups)
    if len(unique_groups) != 50:
        raise ValueError(f"예상한 50개 부품 그룹과 다릅니다: {len(unique_groups)}")

    first = GroupShuffleSplit(n_splits=1, test_size=10, random_state=SEED)
    train_val_indices, test_indices = next(first.split(np.zeros(len(rows)), labels, groups))
    train_val_groups = groups[train_val_indices]
    second = GroupShuffleSplit(n_splits=1, test_size=10, random_state=SEED + 1)
    train_relative, val_relative = next(
        second.split(
            np.zeros(len(train_val_indices)),
            labels[train_val_indices],
            train_val_groups,
        )
    )
    split_by_group: dict[str, str] = {}
    for index in train_val_indices[train_relative]:
        split_by_group[groups[index]] = "train"
    for index in train_val_indices[val_relative]:
        split_by_group[groups[index]] = "validation"
    for index in test_indices:
        split_by_group[groups[index]] = "test"

    if set(split_by_group) != set(unique_groups):
        raise AssertionError("모든 그룹이 정확히 한 분할에 들어가지 않았습니다.")
    split_groups = {
        split: {group for group, owner in split_by_group.items() if owner == split}
        for split in ("train", "validation", "test")
    }
    if (
        len(split_groups["train"]) != 30
        or len(split_groups["validation"]) != 10
        or len(split_groups["test"]) != 10
    ):
        raise AssertionError(f"그룹 분할 수가 다릅니다: {split_groups}")
    if (
        split_groups["train"] & split_groups["validation"]
        or split_groups["train"] & split_groups["test"]
        or split_groups["validation"] & split_groups["test"]
    ):
        raise AssertionError("학습·검증·시험 그룹이 겹칩니다.")

    result = []
    for row in rows:
        result.append({**row, "split": split_by_group[row["group"]]})
    for split in ("train", "validation", "test"):
        counts = Counter(row["label"] for row in result if row["split"] == split)
        if set(counts) != {0, 1}:
            raise ValueError(f"{split} 분할에 두 클래스가 모두 없습니다: {dict(counts)}")
    return result


def choose_validation_threshold(
    labels: np.ndarray, margins: np.ndarray
) -> tuple[float, dict[str, Any]]:
    precision, recall, thresholds = precision_recall_curve(labels, margins, pos_label=1)
    if thresholds.size == 0:
        raise ValueError("검증 데이터에서 임계값을 선택할 수 없습니다.")
    p = precision[:-1]
    r = recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = int(np.argmax(f1))
    threshold = float(thresholds[best])
    return threshold, {
        "criterion": "maximum validation F1 for defect class",
        "validation_f1": float(f1[best]),
        "validation_precision": float(p[best]),
        "validation_recall": float(r[best]),
        "threshold": threshold,
    }


def prepare_demo_samples(split_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test_rows = sorted(
        (row for row in split_rows if row["split"] == "test"),
        key=lambda row: (row["group"], row["image_path"]),
    )
    selected: dict[int, list[dict[str, Any]]] = {}
    for label in (0, 1):
        selected[label] = [row for row in test_rows if row["label"] == label][
            :SAMPLES_PER_CLASS
        ]
        if len(selected[label]) != SAMPLES_PER_CLASS:
            raise ValueError(f"시험 샘플의 클래스 {label} 수가 부족합니다.")
    # Select by label and sorted path only; prediction correctness is not a criterion.
    ordered = [selected[label][i] for i in range(SAMPLES_PER_CLASS) for label in (0, 1)]
    PUBLIC_SAMPLES.mkdir(parents=True, exist_ok=True)
    for old_sample in PUBLIC_SAMPLES.glob("sample-*.jpg"):
        old_sample.unlink()
    sample_records = []
    for number, row in enumerate(ordered, start=1):
        sample_id = f"sample-{number:02d}"
        destination = PUBLIC_SAMPLES / f"{sample_id}.jpg"
        shutil.copyfile(PROJECT_ROOT / row["image_path"], destination)
        sample_records.append(
            {
                "id": sample_id,
                "image_path": f"public/samples/{sample_id}.jpg",
                "group": row["group"],
                "label": row["label"],
            }
        )
    return sample_records


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rows = discover_rows()
    counts = Counter(row["label"] for row in rows)
    groups = sorted({row["group"] for row in rows})
    print(
        f"데이터 확인: 그룹 {len(groups)}개, 이미지 {len(rows)}개, "
        f"정상 {counts[0]}개, 불량 {counts[1]}개"
    )
    write_csv(
        DATA_ROOT / "labels.csv",
        rows,
        ["image_path", "mask_path", "label", "group"],
    )

    split_rows = make_group_splits(rows)
    write_csv(
        ARTIFACTS / "split_manifest.csv",
        split_rows,
        ["split", "group", "image_path", "mask_path", "label"],
    )
    for split in ("train", "validation", "test"):
        subset = [row for row in split_rows if row["split"] == split]
        print(
            f"{split}: 그룹 {len({row['group'] for row in subset})}개, "
            f"이미지 {len(subset)}개, 라벨 {dict(Counter(row['label'] for row in subset))}"
        )

    train_rows = [row for row in split_rows if row["split"] == "train"]
    validation_rows = [row for row in split_rows if row["split"] == "validation"]
    test_rows = [row for row in split_rows if row["split"] == "test"]
    x_train_raw = np.vstack(
        [
            extract_file_features(PROJECT_ROOT / row["image_path"])
            for row in train_rows
        ]
    )
    y_train = np.asarray([row["label"] for row in train_rows], dtype=np.int64)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw)
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=SEED,
    )
    classifier.fit(x_train, y_train)

    x_validation_raw = np.vstack(
        [
            extract_file_features(PROJECT_ROOT / row["image_path"])
            for row in validation_rows
        ]
    )
    y_validation = np.asarray(
        [row["label"] for row in validation_rows], dtype=np.int64
    )
    x_validation = scaler.transform(x_validation_raw)
    validation_margins = classifier.decision_function(x_validation)
    threshold, threshold_report = choose_validation_threshold(
        y_validation, validation_margins
    )

    x_test_raw = np.vstack(
        [
            extract_file_features(PROJECT_ROOT / row["image_path"])
            for row in test_rows
        ]
    )
    y_test = np.asarray([row["label"] for row in test_rows], dtype=np.int64)
    x_test = scaler.transform(x_test_raw)
    test_margins = classifier.decision_function(x_test)
    test_predictions = (test_margins >= threshold).astype(np.int64)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "defect_precision": float(
            precision_score(y_test, test_predictions, pos_label=1, zero_division=0)
        ),
        "defect_recall": float(
            recall_score(y_test, test_predictions, pos_label=1, zero_division=0)
        ),
        "confusion_matrix_labels": ["normal(0)", "defect(1)"],
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
        "test_image_count": int(len(y_test)),
        "test_group_count": int(len({row["group"] for row in test_rows})),
        "test_groups": sorted({row["group"] for row in test_rows}),
        "defect_score_definition": (
            "LogisticRegression decision_function raw margin; not accuracy, "
            "probability, confidence, or a calibrated defect probability."
        ),
    }
    wrong_cases = []
    for row, actual, predicted, margin in zip(
        test_rows, y_test, test_predictions, test_margins, strict=True
    ):
        if actual != predicted:
            wrong_cases.append(
                {
                    "image_path": row["image_path"],
                    "mask_path": row["mask_path"],
                    "group": row["group"],
                    "true_label": int(actual),
                    "predicted_label": int(predicted),
                    "defect_margin": float(margin),
                }
            )
    write_csv(
        ARTIFACTS / "misclassified.csv",
        wrong_cases,
        [
            "image_path",
            "mask_path",
            "group",
            "true_label",
            "predicted_label",
            "defect_margin",
        ],
    )
    bundle = {
        "format_version": 1,
        "scaler": scaler,
        "classifier": classifier,
        "threshold": threshold,
        "feature_spec": FEATURE_SPEC,
        "seed": SEED,
    }
    import joblib
    import sklearn
    import skimage
    import sys

    joblib.dump(bundle, ARTIFACTS / "model.joblib")
    sample_records = prepare_demo_samples(split_rows)
    (ARTIFACTS / "demo_samples.json").write_text(
        json.dumps(
            {
                "selection_rule": (
                    "For each true class, take the first two test images ordered by "
                    "(group, image_path), then interleave normal and defect. "
                    "Prediction correctness is not used."
                ),
                "samples": sample_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    preprocessing = {
        "feature_spec": FEATURE_SPEC,
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_image": skimage.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "threshold_selection": threshold_report,
        "score_notice": (
            "defect_margin is a raw decision-function margin, not accuracy, "
            "probability, confidence, or a calibrated defect probability."
        ),
        "scaler_fit_split": "train only",
    }
    (ARTIFACTS / "preprocessing.json").write_text(
        json.dumps(preprocessing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = {
        "seed": SEED,
        "dataset": {
            "image_count": len(rows),
            "group_count": len(groups),
            "label_counts": {"normal": counts[0], "defect": counts[1]},
        },
        "split_group_counts": {
            split: len({row["group"] for row in split_rows if row["split"] == split})
            for split in ("train", "validation", "test")
        },
        "validation_threshold": threshold_report,
        "test": test_metrics,
        "misclassified_count": len(wrong_cases),
        "misclassified_cases_file": "misclassified.csv",
    }
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "시험 결과: "
        f"accuracy={test_metrics['accuracy']:.4f}, "
        f"불량 precision={test_metrics['defect_precision']:.4f}, "
        f"불량 recall={test_metrics['defect_recall']:.4f}, "
        f"오분류={len(wrong_cases)}"
    )
    print("혼동행렬 (행=정답 [정상,불량], 열=예측 [정상,불량]):")
    print(matrix)
    print(f"저장 위치: {ARTIFACTS}")


if __name__ == "__main__":
    main()
