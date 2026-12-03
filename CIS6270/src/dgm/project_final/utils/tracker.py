"""
Experiment tracking wrapper unifying Weights & Biases (`wandb`) and deterministic
local JSONL/JSON persistence for multi-seed ICML aggregation and offline plotting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dgm.project_final.config import BASE_CIS_DIR, EVAL_DIR, WANDB_DIR, ensure_project_dirs

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    wandb = None
    HAS_WANDB = False

# WandB API / DB hard limits (tags validated client-side; group enforced server-side).
_WANDB_TAG_MAX = 64
_WANDB_NAME_MAX = 128
_WANDB_GROUP_MAX = 128
_WANDB_JOB_TYPE_MAX = 64


def _wandb_safe_str(value: str, max_len: int, empty: str = "x") -> str:
    """Clamp a WandB string field; keep head..tail so prefix and suffix stay readable."""
    t = (value or "").strip() or empty
    if len(t) <= max_len:
        return t
    keep = max_len - 2
    left = keep // 2
    right = keep - left
    return f"{t[:left]}..{t[-right:]}"


def _wandb_safe_tag(tag: str) -> str:
    """Clamp a WandB tag to the 1–64 character API limit."""
    return _wandb_safe_str(tag, _WANDB_TAG_MAX, empty="tag")


def _short_exp_tag(exp_id: str) -> str:
    """Use the leading exp-tag segment (e.g. baseline5seed) as a filterable WandB tag."""
    return _wandb_safe_tag(exp_id.split("_", 1)[0])


class ExperimentTracker:
    """
    Manages WandB run lifecycle + local JSONL step logs and summary JSON exports.
    Passes `BASE_CIS_DIR` as `dir` to `wandb.init` so WandB writes directly into
    `BASE_CIS_DIR / "wandb"` without creating a nested `wandb/wandb` folder.
    """

    def __init__(
        self,
        run_name: str,
        group: str,
        job_type: str,
        config: Dict[str, Any],
        tags: Optional[Sequence[str]] = None,
        exp_dir: Optional[Path] = None,
        exp_id: Optional[str] = None,
        project: str = "cis6270-responsive-idp-dgm",
        entity: Optional[str] = None,
        mode: str = "online",  # "online", "offline", or "disabled"
    ) -> None:
        ensure_project_dirs()
        # WandB automatically appends `/wandb` to `WANDB_DIR` / `dir`!
        wandb_root_parent = WANDB_DIR.parent if WANDB_DIR.name == "wandb" else BASE_CIS_DIR
        os.environ["WANDB_DIR"] = str(wandb_root_parent)

        self.run_name = run_name
        self.exp_id = exp_id
        base_eval_dir = exp_dir if exp_dir is not None else EVAL_DIR
        self.local_dir = base_eval_dir / "runs" / group
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.step_log_path = self.local_dir / f"{run_name}_steps.jsonl"
        self.summary_path = self.local_dir / f"{run_name}_summary.json"

        # Prefer full exp_id in name/group; clamp to WandB limits (full ids stay in config).
        raw_name = f"{exp_id}__{run_name}" if exp_id else run_name
        raw_group = f"{exp_id}__{group}" if exp_id else group
        wb_name = _wandb_safe_str(raw_name, _WANDB_NAME_MAX, empty="run")
        wb_group = _wandb_safe_str(raw_group, _WANDB_GROUP_MAX, empty="group")
        wb_job_type = _wandb_safe_str(job_type, _WANDB_JOB_TYPE_MAX, empty="job")
        wb_tags = [_wandb_safe_tag(t) for t in (tags or []) if str(t).strip()]
        if exp_id:
            short = _short_exp_tag(exp_id)
            if short not in wb_tags:
                wb_tags.insert(0, short)

        full_config = dict(config)
        if exp_id:
            full_config["exp_id"] = exp_id
        full_config["wandb_name_full"] = raw_name
        full_config["wandb_group_full"] = raw_group

        self.enabled = HAS_WANDB and (mode != "disabled")
        self.run = None
        if self.enabled:
            self.run = wandb.init(
                project=project,
                entity=entity,
                name=wb_name,
                group=wb_group,
                job_type=wb_job_type,
                tags=wb_tags,
                config=full_config,
                dir=str(wandb_root_parent),
                mode=mode,
                reinit="finish_previous",
            )

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log step metrics both to local JSONL and to WandB."""
        record = {"step": step, **metrics}
        with self.step_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self.enabled and self.run is not None:
            wandb.log(metrics, step=step)

    def log_sequence_table(
        self,
        sequences: Sequence[str],
        per_seq_metrics: Sequence[Dict[str, Any]],
        top_k: int = 25,
    ) -> None:
        """Upload top generated IDP candidates and their biophysical scores to WandB."""
        paired = list(zip(sequences, per_seq_metrics))
        paired.sort(key=lambda item: (not item[1].get("pass_all", False), item[1].get("total_mae", 999.0)))
        top_items = paired[:top_k]

        table_path = self.local_dir / f"{self.run_name}_top_sequences.json"
        with table_path.open("w", encoding="utf-8") as f:
            json.dump([{"sequence": s, **m} for s, m in top_items], f, indent=2)

        if self.enabled and self.run is not None and top_items:
            cols = ["rank", "sequence", "length", "pass_all", "disorder", "kappa_cider", "esm2_ppl"]
            rows: List[List[Any]] = []
            for r_idx, (seq, m) in enumerate(top_items):
                rows.append([
                    r_idx + 1,
                    seq,
                    len(seq),
                    bool(m.get("pass_all", False)),
                    float(m.get("disorder", -1.0)),
                    float(m.get("kappa_cider", -1.0)),
                    float(m.get("esm2_ppl", -1.0)),
                ])
            wandb.log({"candidates/top_sequences": wandb.Table(columns=cols, data=rows)})

    def log_figure(self, key: str, fig_path: Path) -> None:
        """Upload a saved PNG plot to WandB."""
        if self.enabled and self.run is not None and fig_path.exists():
            wandb.log({key: wandb.Image(str(fig_path))})

    def finish(self, summary: Optional[Dict[str, Any]] = None) -> None:
        """Persist final run summary to disk and close WandB run cleanly."""
        if summary is not None:
            with self.summary_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            if self.enabled and self.run is not None:
                for k, v in summary.items():
                    self.run.summary[k] = v
        if self.enabled and self.run is not None:
            wandb.finish()
