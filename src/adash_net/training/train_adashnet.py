from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import h5py
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from adash_net.models import AdaSHNet, SH_ORDER_SPLITS
from adash_net.training.losses import mse_patch_loss


class HDF5PatchDataset(Dataset):
    """HDF5 dataset with datasets named inputs/targets or lardi/hardi."""

    def __init__(self, h5_path: str | Path, load_to_memory: bool = True) -> None:
        self.h5_path = Path(h5_path)
        self.load_to_memory = load_to_memory
        self.h5_file: Optional[h5py.File] = None

        with h5py.File(self.h5_path, "r") as f:
            if "inputs" in f and "targets" in f:
                self.input_key = "inputs"
                self.target_key = "targets"
            elif "lardi" in f and "hardi" in f:
                self.input_key = "lardi"
                self.target_key = "hardi"
            else:
                raise KeyError("HDF5 must contain inputs/targets or lardi/hardi datasets.")

            self.length = int(f[self.input_key].shape[0])
            self.sample_shape = tuple(f[self.input_key].shape[1:])

            print(f"Loading HDF5: {self.h5_path}")
            print(f"  samples: {self.length:,}")
            print(f"  inputs : {f[self.input_key].shape}")
            print(f"  targets: {f[self.target_key].shape}")

            if load_to_memory:
                self.inputs = torch.from_numpy(f[self.input_key][:]).float()
                self.targets = torch.from_numpy(f[self.target_key][:]).float()
            else:
                self.inputs = None
                self.targets = None

        if not load_to_memory:
            self.h5_file = h5py.File(self.h5_path, "r")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self.load_to_memory:
            x = self.inputs[index]
            y = self.targets[index]
        else:
            assert self.h5_file is not None
            x = torch.from_numpy(self.h5_file[self.input_key][index]).float()
            y = torch.from_numpy(self.h5_file[self.target_key][index]).float()
        return {"input": x, "target": y}

    def close(self) -> None:
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None

    def __del__(self) -> None:
        self.close()


class Trainer:
    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        self.device = torch.device(
            cfg["device"] if cfg["device"] == "cpu" or torch.cuda.is_available() else "cpu"
        )
        self.save_dir = Path(cfg["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        (self.save_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        dataset = HDF5PatchDataset(cfg["h5_path"], load_to_memory=cfg["load_to_memory"])
        if not dataset.sample_shape or dataset.sample_shape[0] != cfg["in_channels"]:
            raise ValueError(
                "Expected HDF5 samples to be channel-first [C,D,H,W]. "
                f"Got sample shape {dataset.sample_shape}."
            )

        if 0.0 < cfg["val_ratio"] < 1.0:
            val_size = max(1, int(len(dataset) * cfg["val_ratio"]))
            train_size = len(dataset) - val_size
            generator = torch.Generator().manual_seed(cfg["seed"])
            train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
        else:
            train_ds, val_ds = dataset, None

        self.train_loader = DataLoader(
            train_ds,
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            pin_memory=self.device.type == "cuda" and cfg["num_workers"] > 0,
            drop_last=False,
        )
        self.val_loader = None if val_ds is None else DataLoader(
            val_ds,
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=self.device.type == "cuda" and cfg["num_workers"] > 0,
            drop_last=False,
        )

        self.model = AdaSHNet(
            in_channels=cfg["in_channels"],
            out_channels=cfg["in_channels"],
            base_channels=cfg["base_channels"],
            sh_order_splits=tuple(cfg["sh_order_splits"]),
        ).to(self.device)
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg["epochs"], eta_min=cfg["min_lr"]
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg["use_amp"] and self.device.type == "cuda")
        self.best_val_loss = float("inf")
        self.early_stop_counter = 0

    def _run_batch(self, batch: Dict[str, torch.Tensor], train: bool) -> float:
        inputs = batch["input"].to(self.device, non_blocking=True)
        targets = batch["target"].to(self.device, non_blocking=True)

        if train:
            self.optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=self.cfg["use_amp"] and self.device.type == "cuda"):
            loss, _ = mse_patch_loss(self.model, inputs, targets)

        if train:
            self.scaler.scale(loss).backward()
            if self.cfg["grad_clip"] and self.cfg["grad_clip"] > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()

        return float(loss.detach().cpu())

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        losses = []
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.cfg['epochs']} [train]")
        for batch in pbar:
            loss = self._run_batch(batch, train=True)
            losses.append(loss)
            pbar.set_postfix(mse=f"{sum(losses) / len(losses):.6f}")
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def validate(self, epoch: int) -> Optional[float]:
        if self.val_loader is None:
            return None
        self.model.eval()
        losses = []
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch + 1}/{self.cfg['epochs']} [val]")
        for batch in pbar:
            loss = self._run_batch(batch, train=False)
            losses.append(loss)
            pbar.set_postfix(mse=f"{sum(losses) / len(losses):.6f}")
        return sum(losses) / max(1, len(losses))

    def save_checkpoint(self, epoch: int, filename: str, val_loss: Optional[float] = None) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cfg": self.cfg,
            "val_loss": val_loss,
        }
        torch.save(state, self.save_dir / filename)

    def fit(self) -> None:
        start = time.time()
        log_path = self.save_dir / "training_log.csv"
        log_path.write_text("epoch,lr,train_mse,val_mse\n", encoding="utf-8")

        for epoch in range(self.cfg["epochs"]):
            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate(epoch) if (epoch + 1) % self.cfg["val_interval"] == 0 else None
            self.scheduler.step()
            lr = self.optimizer.param_groups[0]["lr"]

            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"{epoch + 1},{lr:.8e},{train_loss:.8f},{'' if val_loss is None else f'{val_loss:.8f}'}\n")

            print(
                f"Epoch {epoch + 1}: train_mse={train_loss:.8f}, "
                f"val_mse={val_loss if val_loss is not None else 'NA'}, lr={lr:.3e}"
            )
            self.save_checkpoint(epoch, "adashnet_latest.pth", val_loss=val_loss)

            if val_loss is not None:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.early_stop_counter = 0
                    self.save_checkpoint(epoch, "adashnet_best.pth", val_loss=val_loss)
                else:
                    self.early_stop_counter += 1
                    if self.early_stop_counter >= self.cfg["patience"]:
                        print(f"Early stopping at epoch {epoch + 1}.")
                        break

            if self.cfg["snapshot_interval"] > 0 and (epoch + 1) % self.cfg["snapshot_interval"] == 0:
                self.save_checkpoint(epoch, f"adashnet_epoch{epoch + 1}.pth", val_loss=val_loss)

        elapsed = (time.time() - start) / 3600
        print(f"Training finished in {elapsed:.2f} hours. Checkpoints saved to {self.save_dir}")


def parse_args() -> Dict:
    parser = argparse.ArgumentParser(description="Train AdaSH-Net with ordinary MSE loss.")
    parser.add_argument("--h5_path", required=True, help="HDF5 file with inputs/targets datasets")
    parser.add_argument("--save_dir", default="checkpoints/adashnet", help="Checkpoint/log directory")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--load_to_memory", action="store_true", default=True)
    parser.add_argument("--no_load_to_memory", dest="load_to_memory", action="store_false")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--in_channels", type=int, default=28)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--snapshot_interval", type=int, default=10)
    args = parser.parse_args()

    return {
        "h5_path": args.h5_path,
        "save_dir": args.save_dir,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "device": args.device,
        "num_workers": args.num_workers,
        "load_to_memory": args.load_to_memory,
        "val_ratio": args.val_ratio,
        "val_interval": args.val_interval,
        "base_channels": args.base_channels,
        "in_channels": args.in_channels,
        "sh_order_splits": list(SH_ORDER_SPLITS),
        "grad_clip": args.grad_clip,
        "use_amp": args.use_amp,
        "patience": args.patience,
        "seed": args.seed,
        "snapshot_interval": args.snapshot_interval,
    }


def main() -> None:
    trainer = Trainer(parse_args())
    trainer.fit()


if __name__ == "__main__":
    main()
