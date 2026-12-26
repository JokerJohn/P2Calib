"""Undo/redo store and JSON import/export of per-sample annotations."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .models import CalibrationSample, SampleAnnotation


@dataclass
class AnnotationStore:
    """Small undo/redo wrapper for sample annotations."""

    undo_stack: List[Dict[str, dict]] = field(default_factory=list)
    redo_stack: List[Dict[str, dict]] = field(default_factory=list)

    def snapshot(self, samples: List[CalibrationSample]) -> Dict[str, dict]:
        return {sample.sample_id: copy.deepcopy(sample.annotation.to_dict()) for sample in samples}

    def push(self, samples: List[CalibrationSample],
             only: List[CalibrationSample] = None) -> None:
        """Snapshot for undo. Pass `only=[sample]` for single-frame edits: a
        full snapshot deep-copies every annotation (support points, contours),
        which on 200+ sample datasets costs seconds per edit and made ROI
        editing feel frozen. Partial snapshots undo/redo just those samples."""
        self.undo_stack.append(self.snapshot(only if only is not None else samples))
        self.redo_stack.clear()

    def _restore(self, samples: List[CalibrationSample], snapshot: Dict[str, dict]) -> None:
        for sample in samples:
            if sample.sample_id in snapshot:
                sample.annotation = SampleAnnotation.from_dict(snapshot[sample.sample_id])

    def _counterpart(self, samples: List[CalibrationSample], snapshot: Dict[str, dict]) -> Dict[str, dict]:
        # Snapshot the CURRENT state of exactly the samples the popped
        # snapshot covers, so partial undo entries stay partial on redo.
        subset = [s for s in samples if s.sample_id in snapshot]
        return self.snapshot(subset)

    def undo(self, samples: List[CalibrationSample]) -> bool:
        if not self.undo_stack:
            return False
        snap = self.undo_stack.pop()
        self.redo_stack.append(self._counterpart(samples, snap))
        self._restore(samples, snap)
        return True

    def redo(self, samples: List[CalibrationSample]) -> bool:
        if not self.redo_stack:
            return False
        snap = self.redo_stack.pop()
        self.undo_stack.append(self._counterpart(samples, snap))
        self._restore(samples, snap)
        return True


def export_annotations(samples: List[CalibrationSample], path: Path) -> None:
    data = {sample.sample_id: sample.annotation.to_dict() for sample in samples}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def import_annotations(samples: List[CalibrationSample], path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for sample in samples:
        if sample.sample_id in data:
            sample.annotation = SampleAnnotation.from_dict(data[sample.sample_id])
