"""Lightning training callbacks for socaJEPA GPU VRAM, throughput, and gaze gradient logging."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch

try:
    import lightning as pl

    _CallbackBase = pl.Callback
except ImportError:  # pragma: no cover - allows minimal CPU unit tests without lightning
    class _CallbackBase:  # type: ignore[no-redef]
        pass


class GpuVramAndThroughputCallback(_CallbackBase):
    """Log GPU VRAM (alloc/peak/reserved) and step/epoch wall-clock throughput during training."""

    def __init__(self, run_dir: Path, log_every_n_steps: int = 50):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self._epoch_t0: float | None = None
        self._batch_t0: float | None = None
        self._step_times_ms: list[float] = []
        self._epoch_records: list[dict] = []
        self._loaded_prior: bool = False

    @staticmethod
    def _is_cuda_device(device) -> bool:
        return torch.cuda.is_available() and torch.device(device).type == "cuda"

    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_t0 = time.perf_counter()
        self._step_times_ms = []
        if self._is_cuda_device(pl_module.device):
            torch.cuda.reset_peak_memory_stats(pl_module.device)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        now = time.perf_counter()
        if self._epoch_t0 is None:
            # Handles mid-epoch resume where on_train_epoch_start is skipped.
            self._epoch_t0 = now
        self._batch_t0 = now

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._batch_t0 is not None:
            step_ms = (time.perf_counter() - self._batch_t0) * 1000.0
            self._step_times_ms.append(step_ms)
        else:
            step_ms = 0.0

        if batch_idx > 0 and batch_idx % 25 == 0 and self._is_cuda_device(pl_module.device):
            gc.collect()

        if batch_idx % self.log_every_n_steps != 0:
            return

        metrics = {"train/sys/step_ms": step_ms}
        if self._is_cuda_device(pl_module.device):
            dev = pl_module.device
            gb = float(1024**3)
            metrics["train/sys/vram_alloc_gb"] = torch.cuda.memory_allocated(dev) / gb
            metrics["train/sys/vram_peak_alloc_gb"] = torch.cuda.max_memory_allocated(dev) / gb
            metrics["train/sys/vram_peak_reserved_gb"] = torch.cuda.max_memory_reserved(dev) / gb
        pl_module.log_dict(metrics, on_step=True, sync_dist=False)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch_sec = (time.perf_counter() - self._epoch_t0) if self._epoch_t0 is not None else 0.0
        times = sorted(self._step_times_ms)
        median_ms = times[len(times) // 2] if times else 0.0
        mean_ms = (sum(times) / len(times)) if times else 0.0
        if self._is_cuda_device(pl_module.device):
            dev = pl_module.device
            gb = float(1024**3)
            peak_alloc_gb = torch.cuda.max_memory_allocated(dev) / gb
            peak_res_gb = torch.cuda.max_memory_reserved(dev) / gb
            gpu_name = torch.cuda.get_device_name(dev)
        else:
            peak_alloc_gb = 0.0
            peak_res_gb = 0.0
            gpu_name = "cpu"

        pl_module.log_dict(
            {
                "train/sys/epoch_sec": epoch_sec,
                "train/sys/epoch_peak_vram_alloc_gb": peak_alloc_gb,
                "train/sys/epoch_peak_vram_reserved_gb": peak_res_gb,
                "train/sys/epoch_median_step_ms": median_ms,
            },
            on_epoch=True,
            sync_dist=True,
        )

        if not getattr(trainer, "is_global_zero", True):
            return

        cur_epoch = int(getattr(trainer, "current_epoch", len(self._epoch_records)))
        out_path = self.run_dir / "train_efficiency.json"
        if not self._loaded_prior:
            self._loaded_prior = True
            if out_path.is_file() and cur_epoch > 0:
                try:
                    prior = json.loads(out_path.read_text())
                    prior_epochs = prior.get("epochs", []) if isinstance(prior, dict) else []
                    kept = [r for r in prior_epochs if isinstance(r, dict) and int(r.get("epoch", -1)) < cur_epoch]
                    if kept:
                        self._epoch_records = kept + self._epoch_records
                except Exception:
                    pass

        rec = {
            "epoch": cur_epoch,
            "device": gpu_name,
            "num_steps": len(times),
            "epoch_sec": round(epoch_sec, 2),
            "median_step_ms": round(median_ms, 2),
            "mean_step_ms": round(mean_ms, 2),
            "peak_alloc_gb": round(peak_alloc_gb, 3),
            "peak_reserved_gb": round(peak_res_gb, 3),
        }
        # Deduplicate by epoch so re-running an epoch replaces its entry cleanly.
        self._epoch_records = [r for r in self._epoch_records if int(r.get("epoch", -1)) != cur_epoch]
        self._epoch_records.append(rec)
        self._epoch_records.sort(key=lambda r: int(r.get("epoch", -1)))
        print(
            f"[Efficiency] Epoch {rec['epoch']} | {gpu_name} | "
            f"peak_alloc={rec['peak_alloc_gb']:.2f} GB | peak_reserved={rec['peak_reserved_gb']:.2f} GB | "
            f"epoch_time={rec['epoch_sec']:.1f}s | median={rec['median_step_ms']:.1f} ms/step",
            flush=True,
        )
        summary = {
            "device": gpu_name,
            "max_peak_alloc_gb": round(max(r["peak_alloc_gb"] for r in self._epoch_records), 3),
            "max_peak_reserved_gb": round(max(r["peak_reserved_gb"] for r in self._epoch_records), 3),
            "epochs": self._epoch_records,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        tmp_path.write_text(json.dumps(summary, indent=2) + "\n")
        tmp_path.replace(out_path)


class SocaGazeGradNormCallback(_CallbackBase):
    """Log L2 gradient norms of socaJEPA gaze_head and scout before optimizer.step()."""

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        from models.socajepa import SocaViT

        l1 = pl_module.model.get_level(1)
        soca = None
        for mod in l1.modules():
            if isinstance(mod, SocaViT):
                soca = mod
                break
        if soca is None or soca.tokenizer.gaze_head is None:
            return
        targets = (
            ("gaze_head", soca.tokenizer.gaze_head),
            ("scout", soca.tokenizer.scout),
            ("coarse_idm", getattr(l1, "coarse_idm", None)),
        )
        for tag, submod in targets:
            if submod is None:
                continue
            grads = [p.grad.detach().float() for p in submod.parameters() if p.grad is not None]
            if not grads:
                continue
            grad_norm = torch.sqrt(sum((g * g).sum() for g in grads))
            if torch.isfinite(grad_norm):
                pl_module.log(f"train/soca/{tag}_grad_norm", grad_norm, on_step=True, sync_dist=False)
