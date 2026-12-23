from collections.abc import Sequence

import numpy as np

from src.core.interfaces import BaseEvaluator
from src.core.models import BoundingBox, EvaluationMetrics, RecognizedText


def compute_box_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    inter_x_min = max(box_a.x_min, box_b.x_min)
    inter_y_min = max(box_a.y_min, box_b.y_min)
    inter_x_max = min(box_a.x_max, box_b.x_max)
    inter_y_max = min(box_a.y_max, box_b.y_max)
    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    intersection = inter_width * inter_height
    if intersection == 0:
        return 0.0
    union = box_a.area + box_b.area - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def normalize_ocr_text(text: str, case_sensitive: bool = False) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed if case_sensitive else collapsed.lower()


def levenshtein_distance(
    source: Sequence[str] | str, target: Sequence[str] | str
) -> int:
    len_src = len(source)
    len_tgt = len(target)
    if len_src == 0:
        return len_tgt
    if len_tgt == 0:
        return len_src

    previous_row = list(range(len_tgt + 1))
    for i, src_item in enumerate(source, start=1):
        current_row = [i]
        for j, tgt_item in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if src_item == tgt_item else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row
    return previous_row[-1]


def compute_cer(predicted: str, target: str, case_sensitive: bool = False) -> float:
    pred_norm = normalize_ocr_text(predicted, case_sensitive=case_sensitive)
    tgt_norm = normalize_ocr_text(target, case_sensitive=case_sensitive)
    if not tgt_norm:
        return 0.0 if not pred_norm else 1.0
    distance = levenshtein_distance(pred_norm, tgt_norm)
    return float(distance / len(tgt_norm))


def compute_wer(predicted: str, target: str, case_sensitive: bool = False) -> float:
    pred_words = normalize_ocr_text(predicted, case_sensitive=case_sensitive).split()
    tgt_words = normalize_ocr_text(target, case_sensitive=case_sensitive).split()
    if not tgt_words:
        return 0.0 if not pred_words else 1.0
    distance = levenshtein_distance(pred_words, tgt_words)
    return float(distance / len(tgt_words))


def match_predictions_to_ground_truth(
    predictions: list[RecognizedText],
    ground_truths: list[RecognizedText],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[RecognizedText, RecognizedText, float]], list[bool]]:
    if not predictions:
        return [], []

    ordered_preds = sorted(
        predictions, key=lambda item: item.box.confidence, reverse=True
    )
    matched_gt_indices: set[int] = set()
    matched_pairs: list[tuple[RecognizedText, RecognizedText, float]] = []
    tp_flags: list[bool] = []

    for pred in ordered_preds:
        best_idx = -1
        best_iou = 0.0
        for gt_idx, gt_item in enumerate(ground_truths):
            if gt_idx in matched_gt_indices:
                continue
            iou = compute_box_iou(pred.box, gt_item.box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = gt_idx

        if best_idx >= 0:
            matched_gt_indices.add(best_idx)
            matched_pairs.append((pred, ground_truths[best_idx], best_iou))
            tp_flags.append(True)
        else:
            tp_flags.append(False)

    return matched_pairs, tp_flags


def compute_average_precision(
    scored_flags: list[tuple[float, bool]], total_ground_truths: int
) -> float:
    if total_ground_truths <= 0 or not scored_flags:
        return 0.0

    ordered = sorted(scored_flags, key=lambda item: item[0], reverse=True)
    tp_cum = 0
    fp_cum = 0
    precisions: list[float] = []
    recalls: list[float] = []

    for _, is_tp in ordered:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        precisions.append(tp_cum / (tp_cum + fp_cum))
        recalls.append(tp_cum / total_ground_truths)

    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])

    change_indices = np.where(mrec[1:] != mrec[:-1])[0]
    area = np.sum(
        (mrec[change_indices + 1] - mrec[change_indices]) * mpre[change_indices + 1]
    )
    return float(np.clip(area, 0.0, 1.0))


MAP_SWEEP_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.5 + 0.05 * step, 2) for step in range(10)
)


class OCREvaluator(BaseEvaluator):
    def __init__(
        self,
        iou_threshold: float = 0.5,
        case_sensitive: bool = False,
        ignore_illegible: bool = True,
    ) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError(
                f"iou_threshold must be in (0.0, 1.0], got {iou_threshold}"
            )
        self._iou_threshold = iou_threshold
        self._case_sensitive = case_sensitive
        self._ignore_illegible = ignore_illegible

    @property
    def name(self) -> str:
        return "ocr_evaluator"

    def evaluate(
        self,
        predictions: list[list[RecognizedText]],
        ground_truths: list[list[RecognizedText]],
        latencies_ms: list[float],
    ) -> EvaluationMetrics:
        if len(predictions) != len(ground_truths):
            raise ValueError(
                "predictions and ground_truths must have equal image counts"
            )
        if latencies_ms and len(latencies_ms) != len(predictions):
            raise ValueError("latencies_ms length must match image count when provided")

        total_tp = 0
        total_fp = 0
        total_gt = 0
        ious: list[float] = []
        scored_flags: list[tuple[float, bool]] = []
        matched_pairs_all: list[tuple[RecognizedText, RecognizedText]] = []
        unmatched_text_lengths = 0
        gt_char_total = 0
        sweep_flags: dict[float, list[tuple[float, bool]]] = {
            threshold: [] for threshold in MAP_SWEEP_THRESHOLDS
        }

        for pred_list, gt_list in zip(predictions, ground_truths, strict=True):
            filtered_gt = self._filter_ground_truths(gt_list)
            total_gt += len(filtered_gt)
            gt_char_total += sum(self._normalized_length(item) for item in filtered_gt)
            ordered_preds = sorted(
                pred_list, key=lambda item: item.box.confidence, reverse=True
            )
            matched, tp_flags = match_predictions_to_ground_truth(
                ordered_preds, filtered_gt, iou_threshold=self._iou_threshold
            )
            matched_gt_ids = {id(gt_item) for _, gt_item, _ in matched}
            unmatched_text_lengths += sum(
                self._normalized_length(item)
                for item in filtered_gt
                if id(item) not in matched_gt_ids
            )
            for pred_item, gt_item, iou in matched:
                ious.append(iou)
                matched_pairs_all.append((pred_item, gt_item))
            for pred_item, is_tp in zip(ordered_preds, tp_flags, strict=True):
                scored_flags.append((pred_item.box.confidence, is_tp))
                if is_tp:
                    total_tp += 1
                else:
                    total_fp += 1
                    unmatched_text_lengths += self._normalized_length(pred_item)
            for threshold in MAP_SWEEP_THRESHOLDS:
                _, sweep_tp_flags = match_predictions_to_ground_truth(
                    ordered_preds, filtered_gt, iou_threshold=threshold
                )
                sweep_flags[threshold].extend(
                    (pred_item.box.confidence, is_tp)
                    for pred_item, is_tp in zip(
                        ordered_preds, sweep_tp_flags, strict=True
                    )
                )

        total_preds = total_tp + total_fp
        precision = (total_tp / total_preds) if total_preds > 0 else 0.0
        recall = (total_tp / total_gt) if total_gt > 0 else 0.0
        f1_score = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )
        mean_iou = float(np.mean(ious)) if ious else 0.0
        mean_ap = compute_average_precision(scored_flags, total_gt)
        sweep_ap = [
            compute_average_precision(flags, total_gt) for flags in sweep_flags.values()
        ]

        word_accuracy, cer, wer = self._compute_recognition_metrics(matched_pairs_all)
        matched_char_distance = self._matched_char_distance(matched_pairs_all)
        end_to_end_cer = (
            (matched_char_distance + unmatched_text_lengths) / gt_char_total
            if gt_char_total > 0
            else 0.0
        )
        fps = self._compute_fps(latencies_ms)

        return EvaluationMetrics(
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1_score),
            mean_iou=mean_iou,
            word_accuracy=word_accuracy,
            character_error_rate=cer,
            fps=fps,
            mean_average_precision=mean_ap,
            word_error_rate=wer,
            end_to_end_cer=float(end_to_end_cer),
            map_at_75=float(sweep_ap[MAP_SWEEP_THRESHOLDS.index(0.75)]),
            map_50_95=float(np.mean(sweep_ap)),
        )

    def _normalized_length(self, item: RecognizedText) -> int:
        return len(normalize_ocr_text(item.text, case_sensitive=self._case_sensitive))

    def _matched_char_distance(
        self, matched_pairs: list[tuple[RecognizedText, RecognizedText]]
    ) -> int:
        return sum(
            levenshtein_distance(
                normalize_ocr_text(pred.text, case_sensitive=self._case_sensitive),
                normalize_ocr_text(gt.text, case_sensitive=self._case_sensitive),
            )
            for pred, gt in matched_pairs
        )

    def _filter_ground_truths(
        self, ground_truths: list[RecognizedText]
    ) -> list[RecognizedText]:
        if not self._ignore_illegible:
            return list(ground_truths)
        return [
            item
            for item in ground_truths
            if item.text.strip() and item.text.strip() != "###"
        ]

    def _compute_recognition_metrics(
        self, matched_pairs: list[tuple[RecognizedText, RecognizedText]]
    ) -> tuple[float, float, float]:
        if not matched_pairs:
            return 0.0, 1.0, 1.0

        exact_matches = 0
        total_char_dist = 0
        total_char_len = 0
        total_word_dist = 0
        total_word_len = 0

        for pred_item, gt_item in matched_pairs:
            pred_norm = normalize_ocr_text(
                pred_item.text, case_sensitive=self._case_sensitive
            )
            gt_norm = normalize_ocr_text(
                gt_item.text, case_sensitive=self._case_sensitive
            )
            if pred_norm == gt_norm:
                exact_matches += 1

            total_char_dist += levenshtein_distance(pred_norm, gt_norm)
            total_char_len += len(gt_norm)

            pred_words = pred_norm.split()
            gt_words = gt_norm.split()
            total_word_dist += levenshtein_distance(pred_words, gt_words)
            total_word_len += len(gt_words)

        word_accuracy = exact_matches / len(matched_pairs)
        cer = (total_char_dist / total_char_len) if total_char_len > 0 else 0.0
        wer = (total_word_dist / total_word_len) if total_word_len > 0 else 0.0
        return float(word_accuracy), float(cer), float(wer)

    def _compute_fps(self, latencies_ms: list[float]) -> float:
        valid = [value for value in latencies_ms if value > 0.0]
        if not valid:
            return 0.0
        mean_ms = float(np.mean(valid))
        return float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
