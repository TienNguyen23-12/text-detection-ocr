from collections.abc import Sequence
from itertools import groupby

import numpy as np

from src.core.interfaces import BaseEvaluator
from src.core.models import BoundingBox, EvaluationMetrics, RecognizedText

ILLEGIBLE_TEXT = "###"
IGNORED_REGION_MIN_COVERAGE = 0.5
SAME_LINE_MIN_VERTICAL_OVERLAP = 0.5
SAME_LINE_MAX_GAP_IN_HEIGHTS = 1.0


def compute_intersection_area(box_a: BoundingBox, box_b: BoundingBox) -> int:
    inter_width = min(box_a.x_max, box_b.x_max) - max(box_a.x_min, box_b.x_min)
    inter_height = min(box_a.y_max, box_b.y_max) - max(box_a.y_min, box_b.y_min)
    return max(0, inter_width) * max(0, inter_height)


def compute_box_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    intersection = compute_intersection_area(box_a, box_b)
    if intersection == 0:
        return 0.0
    union = box_a.area + box_b.area - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def is_illegible(item: RecognizedText) -> bool:
    return item.text.strip() == ILLEGIBLE_TEXT


def merge_into_text_lines(items: list[RecognizedText]) -> list[RecognizedText]:
    legible = [item for item in items if not is_illegible(item)]
    illegible = [item for item in items if is_illegible(item)]
    return [
        _merge_line(line)
        for group in (legible, illegible)
        for line in _group_by_text_line(group)
    ]


def _group_by_text_line(items: list[RecognizedText]) -> list[list[RecognizedText]]:
    lines: list[list[RecognizedText]] = []
    for item in sorted(items, key=lambda entry: entry.box.x_min):
        reachable = [line for line in lines if _continues_line(line[-1].box, item.box)]
        if reachable:
            max(reachable, key=lambda line: line[-1].box.x_max).append(item)
        else:
            lines.append([item])
    return lines


def _continues_line(previous: BoundingBox, current: BoundingBox) -> bool:
    vertical_overlap = min(previous.y_max, current.y_max) - max(
        previous.y_min, current.y_min
    )
    if vertical_overlap < SAME_LINE_MIN_VERTICAL_OVERLAP * min(
        previous.height, current.height
    ):
        return False
    gap = current.x_min - previous.x_max
    return gap <= SAME_LINE_MAX_GAP_IN_HEIGHTS * max(previous.height, current.height)


def _merge_line(line: list[RecognizedText]) -> RecognizedText:
    if len(line) == 1:
        return line[0]
    text = (
        ILLEGIBLE_TEXT
        if is_illegible(line[0])
        else " ".join(item.text.strip() for item in line if item.text.strip())
    )
    return RecognizedText(
        box=BoundingBox(
            x_min=min(item.box.x_min for item in line),
            y_min=min(item.box.y_min for item in line),
            x_max=max(item.box.x_max for item in line),
            y_max=max(item.box.y_max for item in line),
            confidence=float(np.mean([item.box.confidence for item in line])),
        ),
        text=text,
        confidence=float(np.mean([item.confidence for item in line])),
    )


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

    for _, tied_items in groupby(ordered, key=lambda item: item[0]):
        tied_flags = [is_tp for _, is_tp in tied_items]
        tp_cum += tied_flags.count(True)
        fp_cum += tied_flags.count(False)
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
            on_ignored_region = self._flag_ignored_predictions(ordered_preds, gt_list)
            matched_gt_ids = {id(gt_item) for _, gt_item, _ in matched}
            unmatched_text_lengths += sum(
                self._normalized_length(item)
                for item in filtered_gt
                if id(item) not in matched_gt_ids
            )
            for pred_item, gt_item, iou in matched:
                ious.append(iou)
                matched_pairs_all.append((pred_item, gt_item))
            for pred_item, is_tp, is_ignored in zip(
                ordered_preds, tp_flags, on_ignored_region, strict=True
            ):
                if is_ignored and not is_tp:
                    continue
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
                    for pred_item, is_tp, is_ignored in zip(
                        ordered_preds, sweep_tp_flags, on_ignored_region, strict=True
                    )
                    if is_tp or not is_ignored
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

        transcribed_pairs = [
            (pred_item, gt_item)
            for pred_item, gt_item in matched_pairs_all
            if gt_item.text.strip()
        ]
        word_accuracy, cer, wer = self._compute_recognition_metrics(transcribed_pairs)
        matched_char_distance = self._matched_char_distance(transcribed_pairs)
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
        return [item for item in ground_truths if not is_illegible(item)]

    def _flag_ignored_predictions(
        self,
        predictions: list[RecognizedText],
        ground_truths: list[RecognizedText],
    ) -> list[bool]:
        if not self._ignore_illegible:
            return [False] * len(predictions)
        ignored_boxes = [item.box for item in ground_truths if is_illegible(item)]
        return [
            any(
                compute_intersection_area(pred.box, region)
                > IGNORED_REGION_MIN_COVERAGE * pred.box.area
                for region in ignored_boxes
            )
            for pred in predictions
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
