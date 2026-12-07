"""Train the spread U-Net on WildfireSpreadTS (375 m, VIIRS fire, next-day weather forecast).

    python scripts/prepare_wsts.py                 # once: builds the cache
    python scripts/train_spread_wsts.py --epochs 1 --max-samples 500          # quick check
    python scripts/train_spread_wsts.py --epochs 40 --out models/spread_wsts.pt
    python scripts/train_spread_wsts.py --inputs history --out models/spread_wsts_hist.pt   # + fire of days t-1, t-2

Split by year (one of the folds of the benchmark): train 2018 + 2019, validation 2020, test 2021.
Training: random 128 x 128 crops (most centred on a fire pixel), rotations / mirrors with the wind and aspect
vectors turned with the map. Validation / test: full images, every (day t -> day t+1) pair.
Reported: AUC-PR (= average precision, the benchmark's metric) and F1, next to persistence (tomorrow = today).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from firespread.common.config import resolve_path  # noqa: E402
from firespread.common.nn import build_unet, masked_focal_dice_loss, save_checkpoint  # noqa: E402
from firespread.io.wsts import INPUT_SETS, LAYERS, augment, consecutive_pairs, layer_rows, load_index, sample_inputs  # noqa: E402

BINS = 1000
FIRE = LAYERS.index("fire")


class Hist:
    """Score histograms of fire / no-fire pixels: exact enough AUC-PR and F1 for any threshold, tiny memory."""

    def __init__(self) -> None:
        self.pos, self.neg = np.zeros(BINS, np.int64), np.zeros(BINS, np.int64)

    def add(self, prob: np.ndarray, target: np.ndarray) -> None:
        keep = np.isfinite(prob) & np.isfinite(target)
        b = np.clip((prob[keep] * BINS).astype(int), 0, BINS - 1)
        t = target[keep] > 0.5
        self.pos += np.bincount(b[t], minlength=BINS)
        self.neg += np.bincount(b[~t], minlength=BINS)

    def at(self, threshold: float) -> dict[str, float]:
        i = int(round(threshold * BINS))
        tp, fp = self.pos[i:].sum(), self.neg[i:].sum()
        fn = self.pos[:i].sum()
        r = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
        return {"precision": r(tp, tp + fp), "recall": r(tp, tp + fn), "f1": r(2 * tp, 2 * tp + fp + fn), "iou": r(tp, tp + fp + fn)}

    def auc_pr(self) -> float:
        tp = np.cumsum(self.pos[::-1]).astype(float)  # thresholds from high to low
        fp = np.cumsum(self.neg[::-1]).astype(float)
        if tp[-1] == 0:
            return float("nan")
        keep = (tp + fp) > 0
        precision = np.where(keep, tp / np.maximum(tp + fp, 1), 1.0)
        recall = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    def report(self, threshold: float = 0.5) -> dict[str, float]:
        return {**self.at(threshold), "auc_pr": self.auc_pr()}


class Crops:
    """Training crops (a torch map-style dataset; module level so DataLoader workers can pickle it)."""

    def __init__(self, pairs, cache, rows, inputs, mean, std, crop, fire_centred, seed):
        self.pairs, self.cache, self.rows, self.inputs = pairs, cache, rows, inputs
        self.mean, self.std, self.crop, self.fire_centred, self.seed = mean, std, crop, fire_centred, seed
        self.arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        import torch

        if (file := self.pairs[i][0]) not in self.arrays:
            self.arrays[file] = np.load(self.cache / file, mmap_mode="r")
        r = np.random.default_rng((self.seed, i, int(torch.randint(1 << 30, ()))))
        t = self.pairs[i][1]
        arr = self.arrays[file]
        H, W, c = arr.shape[2], arr.shape[3], self.crop
        fire_rc = np.argwhere(np.asarray(arr[t, FIRE]) > 0.5)
        if len(fire_rc) and r.random() < self.fire_centred:
            cy, cx = fire_rc[r.integers(len(fire_rc))]
            top, left = cy - c // 2 + r.integers(-c // 4, c // 4 + 1), cx - c // 2 + r.integers(-c // 4, c // 4 + 1)
        else:
            top, left = r.integers(0, max(H - c, 0) + 1), r.integers(0, max(W - c, 0) + 1)
        top, left = int(np.clip(top, 0, max(H - c, 0))), int(np.clip(left, 0, max(W - c, 0)))
        win = (slice(top, top + c), slice(left, left + c))
        x = sample_inputs(arr, t, self.rows, win)
        y = np.asarray(arr[t + 1, FIRE][win], np.float32)
        x, y = augment(x, y, self.inputs, r)
        ph, pw = c - x.shape[1], c - x.shape[2]  # small fires: pad to the crop size, padding ignored (-1)
        if ph or pw:
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), constant_values=np.nan)
            y = np.pad(y, ((0, ph), (0, pw)), constant_values=-1)
        x = np.nan_to_num((x - self.mean[:, None, None]) / self.std[:, None, None], nan=0.0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y[None].astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw/wildfire_spread_ts")
    parser.add_argument("--inputs", default="pipeline", help=f"preset ({', '.join(INPUT_SETS)}) or comma-separated layers")
    parser.add_argument("--train-years", default="2018,2019")
    parser.add_argument("--val-years", default="2020")
    parser.add_argument("--test-years", default="2021")
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--fire-centred", type=float, default=0.8, help="share of training crops centred on a fire pixel")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=None, help="limit training samples (quick tests)")
    parser.add_argument("--val-samples", type=int, default=600, help="validation pairs scored each epoch (all at the end)")
    parser.add_argument("--max-eval", type=int, default=None, help="limit the final validation / test pairs (quick tests)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="models/spread_wsts.pt")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = INPUT_SETS.get(args.inputs) or [n.strip() for n in args.inputs.split(",") if n.strip()]
    rows = layer_rows(inputs)
    cache = resolve_path(args.data) / "cache"
    index = load_index(cache)
    print(f"device: {device}{' (' + torch.cuda.get_device_name(0) + ')' if device == 'cuda' else ''}")
    print(f"inputs ({len(inputs)}): {inputs}")

    years = {s: {int(y) for y in getattr(args, f"{s}_years").split(",")} for s in ("train", "val", "test")}
    fires = list(index["fires"].values())
    pairs = {s: [(f["file"], t) for f in fires if f["year"] in years[s] for t in consecutive_pairs(f["dates"])] for s in years}
    if args.max_samples and len(pairs["train"]) > args.max_samples:
        pairs["train"] = [pairs["train"][i] for i in rng.choice(len(pairs["train"]), args.max_samples, replace=False)]
    for s in years:
        print(f"{s:5s} {sorted(years[s])}: {sum(f['year'] in years[s] for f in fires)} fires, {len(pairs[s])} day pairs")

    arrays: dict[str, np.ndarray] = {}

    def array(file: str) -> np.ndarray:
        if file not in arrays:
            arrays[file] = np.load(cache / file, mmap_mode="r")
        return arrays[file]

    # --- normalisation statistics (training fires) ------------------------------------------
    stats = []
    for i in rng.choice(len(pairs["train"]), min(400, len(pairs["train"])), replace=False):
        file, t = pairs["train"][i]
        stats.append(sample_inputs(array(file), t, rows).reshape(len(inputs), -1))
    stats = np.concatenate(stats, axis=1)
    mean, std = np.nanmean(stats, axis=1), np.nanstd(stats, axis=1)
    std = np.where(std > 1e-6, std, 1.0)
    for name, m, s in zip(inputs, mean, std):
        print(f"  {name:11s} mean {m:9.3f}  std {s:9.3f}")
    del stats

    def normalise(x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x - mean[:, None, None]) / std[:, None, None], nan=0.0).astype(np.float32)

    loader = DataLoader(Crops(pairs["train"], cache, rows, inputs, mean, std, args.crop, args.fire_centred, args.seed), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
                        pin_memory=device == "cuda", persistent_workers=args.workers > 0)

    use_amp = device == "cuda"
    model = build_unet(len(inputs), encoder=args.encoder, encoder_weights="imagenet" if args.pretrained else None).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=args.epochs * len(loader))

    def predict(x: np.ndarray) -> np.ndarray:
        """(C, H, W) normalised -> (H, W) probability, full image (padded to a multiple of 32)."""
        h, w = x.shape[1:]
        t = torch.from_numpy(x)[None].to(device)
        t = torch.nn.functional.pad(t, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
            return torch.sigmoid(model(t).float())[0, 0, :h, :w].cpu().numpy()

    def score(split_pairs, name: str = "") -> tuple[Hist, Hist]:
        model.eval()
        unet, persistence = Hist(), Hist()
        t0 = time.time()
        for i, (file, t) in enumerate(split_pairs, 1):
            if name and (i % 500 == 0 or i == len(split_pairs)):
                print(f"    {name}: {i}/{len(split_pairs)} day pairs ({time.time() - t0:.0f} s)", flush=True)
            arr = array(file)
            x = sample_inputs(arr, t, rows)
            y = np.asarray(arr[t + 1, FIRE], np.float32)
            unet.add(predict(normalise(x)), y)
            persistence.add(np.asarray(arr[t, FIRE], np.float32), y)
        return unet, persistence

    val_subset = [pairs["val"][i] for i in sorted(rng.choice(len(pairs["val"]), min(args.val_samples, len(pairs["val"])), replace=False))]
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = out_path.with_suffix(".best_state.pt")
    best_auc, best_epoch = -1.0, -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            loss = masked_focal_dice_loss(logits.float(), yb)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.item())
        val = score(val_subset)[0].report()
        flag = ""
        if val["auc_pr"] > best_auc:
            best_auc, best_epoch = val["auc_pr"], epoch
            torch.save(model.state_dict(), state_path)
            flag = "  <- best"
        print(f"epoch {epoch:3d}/{args.epochs}  loss {np.mean(losses):.4f}  val P {val['precision']:.3f} R {val['recall']:.3f} "
              f"F1 {val['f1']:.3f} AUC-PR {val['auc_pr']:.3f}  ({time.time() - t0:.0f} s){flag}")

    model.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
    state_path.unlink(missing_ok=True)

    if args.max_eval:
        for s_ in ("val", "test"):
            if len(pairs[s_]) > args.max_eval:
                pairs[s_] = [pairs[s_][i] for i in sorted(rng.choice(len(pairs[s_]), args.max_eval, replace=False))]
    print(f"scoring the validation and test years ({len(pairs['val'])} + {len(pairs['test'])} day pairs, full images) ...", flush=True)
    val_hist, _ = score(pairs["val"], "validation")
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    best_t = float(max(thresholds, key=lambda t: np.nan_to_num(val_hist.at(t)["f1"])))
    test_hist, pers_hist = score(pairs["test"], "test")
    results = {
        "persistence": pers_hist.report(0.5),
        "unet@0.5": test_hist.report(0.5),
        f"unet@{best_t}": test_hist.report(best_t),
    }
    keys = ("precision", "recall", "f1", "iou", "auc_pr")
    print(f"\nTest {sorted(years['test'])} ({len(pairs['test'])} day pairs, full images), best epoch {best_epoch} (val AUC-PR {best_auc:.3f})")
    print("| model | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for name, m in results.items():
        print(f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |")

    save_checkpoint(model, out_path, inputs=inputs, encoder=args.encoder, mean=mean, std=std,
                    metrics={k: results["unet@0.5"][k] for k in keys})
    report = {"dataset": "wildfire_spread_ts", "pixel_m": 375.0, "inputs": inputs, "encoder": args.encoder, "epochs": args.epochs,
              "best_epoch": best_epoch, "years": {k: sorted(v) for k, v in years.items()}, "train_pairs": len(pairs["train"]),
              "best_val_threshold": best_t, "test": results}
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path} and {out_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
