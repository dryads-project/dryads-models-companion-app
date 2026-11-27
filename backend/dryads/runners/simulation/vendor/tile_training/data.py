from __future__ import annotations

from .constants import *
from .io_utils import *
from .masks import *
from .targets import *
from .ablation import *

def _list_sequence_files(seqs_root: str, out_name: str = "sequences.pt") -> List[str]:
    files = []
    for dirpath, _, filenames in os.walk(seqs_root):
        if out_name in filenames:
            files.append(os.path.join(dirpath, out_name))
    files.sort()
    return files

def _get_fire_name_from_item(item: Dict, default: str = "") -> str:
    meta = item.get("meta", None)
    if isinstance(meta, dict):
        fn = meta.get("fire_name", "")
        if isinstance(fn, str) and fn:
            return fn
    return default

def _standardize_item_to_internal(item: Dict) -> Dict[str, Any]:
    meta = item.get("meta", {}) if isinstance(item, dict) else {}

    if "x_enc" in item:
        x_dec = item["x_dec"]
        y = item["y"]
        if (not torch.is_tensor(y)) or y.dim() != 4 or y.size(1) != 1:
            raise ValueError("builder y must be [T_out,1,H,W]")
        if (not torch.is_tensor(x_dec)) or x_dec.dim() != 4:
            raise ValueError("builder x_dec must be [T_out,C_dec,H,W]")

        return dict(
            fire_seq=item["x_enc"],
            rel_times_enc=item["rel_enc"],
            decoder_inputs=x_dec.contiguous(),
            target=y[:, 0].contiguous(),
            rel_times_dec=item["rel_dec"],
            meta=meta,
        )

    req = ["fire_seq", "rel_times_enc", "decoder_inputs", "target", "rel_times_dec"]
    for k in req:
        if k not in item:
            raise KeyError(f"sequence item missing key '{k}'")

    return dict(
        fire_seq=item["fire_seq"],
        rel_times_enc=item["rel_times_enc"],
        decoder_inputs=item["decoder_inputs"],
        target=item["target"],
        rel_times_dec=item["rel_times_dec"],
        meta=meta,
    )

def _infer_tout_from_item(item: Dict) -> int:
    t = _standardize_item_to_internal(item)["target"]
    if (not torch.is_tensor(t)) or t.dim() != 3:
        raise ValueError("target must be [T_out,H,W]")
    return int(t.shape[0])

def _infer_cdec_from_item(item: Dict) -> int:
    d = _standardize_item_to_internal(item)["decoder_inputs"]
    if (not torch.is_tensor(d)) or d.dim() != 4:
        raise ValueError("decoder_inputs must be [T_out,C_dec,H,W]")
    return int(d.shape[1])

def _resolve_item_encoder_fire_idx(raw_item: Dict, fire_seq: torch.Tensor, target: torch.Tensor, feedback_ch: int, growth_thr: float) -> int:
    meta = raw_item.get("meta", {}) if isinstance(raw_item, dict) else {}
    if isinstance(meta, dict) and ("encoder_fire_channel_idx" in meta):
        return _resolve_feedback_ch_fixed(int(meta["encoder_fire_channel_idx"]), int(fire_seq.size(1)))
    if int(feedback_ch) == FEEDBACK_CH_AUTO:
        return infer_fire_channel_from_encoder_iou(fire_seq, target, lengths=None, thr=float(growth_thr))
    return _resolve_feedback_ch_fixed(int(feedback_ch), int(fire_seq.size(1)))

def _passes_growth_filter(target_mask_t_hw: torch.Tensor, seed_hw: torch.Tensor, min_growth_per_step: int, thr: float = 0.5) -> bool:
    if int(min_growth_per_step) <= 0:
        return True
    prev = seed_hw > thr
    for t in range(int(target_mask_t_hw.size(0))):
        acc_b = target_mask_t_hw[t] > thr
        gt_new = acc_b & (~prev)
        if int(gt_new.sum().item()) < int(min_growth_per_step):
            return False
        prev = acc_b
    return True

class WindowSequencesDataset(Dataset):
    def __init__(
        self,
        seqs_root: str,
        out_name: str = "sequences.pt",
        cache_one: bool = True,
        expected_tout: int = 2,
        expected_cdec: Optional[int] = None,
        *,
        include_fires: Optional[List[str]] = None,
        exclude_fires: Optional[List[str]] = None,
        min_growth_per_step: int = 0,
        growth_thr: float = 0.5,
        feedback_ch: int = 0,
    ):
        super().__init__()
        self.files = _list_sequence_files(seqs_root, out_name=out_name)
        if not self.files:
            raise FileNotFoundError(f"No {out_name} found under: {seqs_root}")

        self.expected_tout = int(expected_tout)
        self.expected_cdec = None if expected_cdec is None else int(expected_cdec)
        self.include_fires = None if include_fires is None else set(include_fires)
        self.exclude_fires = set(exclude_fires or [])
        self.min_growth_per_step = int(min_growth_per_step)
        self.growth_thr = float(growth_thr)
        self.feedback_ch = int(feedback_ch)

        self.index: List[Tuple[int, int]] = []

        self.encoder_fire_channel_idx: Optional[int] = None
        self.decoder_fire_slot: Optional[int] = None
        self.encoder_feature_names: Optional[List[str]] = None
        self.decoder_feature_names: Optional[List[str]] = None

        print("\n[dataset] building index (with fire filters)...")
        print(f"[dataset] include_fires={None if self.include_fires is None else sorted(self.include_fires)}")
        print(f"[dataset] exclude_fires={sorted(self.exclude_fires)}")
        print(f"[dataset] min_growth_per_step={self.min_growth_per_step}")
        print(f"[dataset] feedback_ch(legacy fallback)={self.feedback_ch} (AUTO={FEEDBACK_CH_AUTO})")

        files_scanned = 0
        for file_idx, p in enumerate(self.files):
            data = _safe_torch_load_sequences(p, map_location="cpu")
            if (not isinstance(data, list)) or len(data) == 0:
                continue
            files_scanned += 1

            fire_name = _get_fire_name_from_item(data[0], default="")
            if self.include_fires is not None and fire_name not in self.include_fires:
                continue
            if fire_name and fire_name in self.exclude_fires:
                continue

            tout0 = _infer_tout_from_item(data[0])
            if tout0 != self.expected_tout:
                raise RuntimeError(f"{p} has T_out={tout0}, expected {self.expected_tout}. Rebuild sequences.")

            cdec0 = _infer_cdec_from_item(data[0])
            if self.expected_cdec is None:
                self.expected_cdec = cdec0
            elif cdec0 != self.expected_cdec:
                raise RuntimeError(f"{p} has C_dec={cdec0}, expected {self.expected_cdec}.")

            for j, raw_item in enumerate(data):
                it = _standardize_item_to_internal(raw_item)
                fire_seq = it["fire_seq"]
                rel_enc = it["rel_times_enc"]
                dec_in = it["decoder_inputs"]
                target = it["target"]
                rel_dec = it["rel_times_dec"]
                meta = it.get("meta", {})

                if (not torch.is_tensor(fire_seq)) or fire_seq.dim() != 4:
                    continue
                if (not torch.is_tensor(rel_enc)) or rel_enc.dim() != 2 or rel_enc.size(-1) != 1:
                    continue
                if (not torch.is_tensor(dec_in)) or dec_in.dim() != 4:
                    continue
                if (not torch.is_tensor(target)) or target.dim() != 3:
                    continue
                if (not torch.is_tensor(rel_dec)) or rel_dec.dim() != 2 or rel_dec.size(-1) != 1:
                    continue
                if int(target.size(0)) != self.expected_tout:
                    continue

                if isinstance(meta, dict):
                    if "encoder_fire_channel_idx" in meta:
                        cur = int(meta["encoder_fire_channel_idx"])
                        if self.encoder_fire_channel_idx is None:
                            self.encoder_fire_channel_idx = cur
                        elif self.encoder_fire_channel_idx != cur:
                            raise RuntimeError("Inconsistent encoder_fire_channel_idx across samples")

                    if "decoder_fire_slot" in meta:
                        cur = int(meta["decoder_fire_slot"])
                        if self.decoder_fire_slot is None:
                            self.decoder_fire_slot = cur
                        elif self.decoder_fire_slot != cur:
                            raise RuntimeError("Inconsistent decoder_fire_slot across samples")

                    if "encoder_feature_names" in meta:
                        cur = list(meta["encoder_feature_names"])
                        if self.encoder_feature_names is None:
                            self.encoder_feature_names = cur
                        elif self.encoder_feature_names != cur:
                            raise RuntimeError("Inconsistent encoder_feature_names across samples")

                    if "decoder_feature_names" in meta:
                        cur = list(meta["decoder_feature_names"])
                        if self.decoder_feature_names is None:
                            self.decoder_feature_names = cur
                        elif self.decoder_feature_names != cur:
                            raise RuntimeError("Inconsistent decoder_feature_names across samples")

                enc_fire_idx = _resolve_item_encoder_fire_idx(
                    raw_item=raw_item,
                    fire_seq=fire_seq,
                    target=target,
                    feedback_ch=self.feedback_ch,
                    growth_thr=self.growth_thr,
                )

                seed_hw = fire_seq[-1, enc_fire_idx]
                if not _passes_growth_filter(target, seed_hw, self.min_growth_per_step, thr=self.growth_thr):
                    continue

                self.index.append((file_idx, j))

        if not self.index:
            raise RuntimeError("Dataset index empty after filtering.")

        print(f"[dataset] files_scanned={files_scanned} kept_samples={len(self.index)}")
        print(f"[dataset] encoder_fire_channel_idx={self.encoder_fire_channel_idx}")
        print(f"[dataset] decoder_fire_slot={self.decoder_fire_slot}")
        if self.encoder_feature_names is not None:
            print(f"[dataset] encoder_feature_names={self.encoder_feature_names}")
        if self.decoder_feature_names is not None:
            print(f"[dataset] decoder_feature_names={self.decoder_feature_names}")

        self._cache_one = bool(cache_one)
        self._cached_file_idx: Optional[int] = None
        self._cached_data: Optional[List[Dict]] = None

    def __len__(self) -> int:
        return len(self.index)

    def _load_file(self, file_idx: int) -> List[Dict]:
        if self._cache_one and self._cached_file_idx == file_idx and self._cached_data is not None:
            return self._cached_data
        data = _safe_torch_load_sequences(self.files[file_idx], map_location="cpu")
        if self._cache_one:
            self._cached_file_idx = file_idx
            self._cached_data = data
        return data

    def __getitem__(self, idx: int):
        file_idx, local = self.index[int(idx)]
        raw_item = self._load_file(file_idx)[local]
        it = _standardize_item_to_internal(raw_item)

        fire_seq = it["fire_seq"].float()
        rel_enc = it["rel_times_enc"].float()
        dec_in = it["decoder_inputs"].float()
        target = it["target"].float()
        rel_dec = it["rel_times_dec"].float()

        T_in = int(fire_seq.size(0))
        if int(rel_enc.size(0)) != T_in:
            raise ValueError("Bad rel_times_enc length")

        return fire_seq, rel_enc, dec_in, target, rel_dec, T_in

def collate_fn(batch):
    fire_seqs, rels_enc, dec_in, targets, rels_dec, lengths = zip(*batch)
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    fire_seq_p = pad_sequence(fire_seqs, batch_first=True, padding_value=0.0)
    rel_enc_p = pad_sequence(rels_enc, batch_first=True, padding_value=0.0)
    decoder_inputs = torch.stack(dec_in, dim=0)
    target_mask = torch.stack(targets, dim=0)
    rel_times_dec = torch.stack(rels_dec, dim=0)
    return fire_seq_p, rel_enc_p, lengths, decoder_inputs, target_mask, rel_times_dec


# =========================================================
# SAMPLER
# =========================================================

class ShardGroupedSampler(Sampler):
    def __init__(self, dataset: WindowSequencesDataset, shuffle_shards: bool = True, shuffle_within_shard: bool = True, seed: int = 42):
        super().__init__()
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.shuffle_shards = bool(shuffle_shards)
        self.shuffle_within_shard = bool(shuffle_within_shard)

        buckets: Dict[int, List[int]] = {}
        for pos, (file_idx, _) in enumerate(self.dataset.index):
            buckets.setdefault(int(file_idx), []).append(int(pos))

        self._buckets = buckets
        self._shard_ids = sorted(buckets.keys())
        self._n = len(self.dataset.index)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        shard_ids = list(self._shard_ids)
        if self.shuffle_shards:
            rng.shuffle(shard_ids)

        for sid in shard_ids:
            positions = self._buckets[sid]
            if self.shuffle_within_shard:
                positions = np.asarray(positions, dtype=np.int64)
                rng.shuffle(positions)
                for p in positions.tolist():
                    yield int(p)
            else:
                for p in positions:
                    yield int(p)

    def __len__(self):
        return self._n


# =========================================================
# SPLITS / DATALOADERS
# =========================================================

def load_fire_splits(split_dir: str) -> Dict[str, List[str]]:
    path = os.path.join(split_dir, "fire_splits.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing fire split file: {path}")
    with open(path, "r") as f:
        obj = json.load(f)

    out = {
        "train": list(obj.get("train", [])),
        "val": list(obj.get("val", [])),
        "test": list(obj.get("test", [])),
    }
    if not out["train"] or not out["val"] or not out["test"]:
        raise RuntimeError(f"Invalid fire split file: {path}")
    return out

def get_dataloaders(
    batch_size: int,
    seqs_root: str,
    split_dir: str,
    num_workers: int = 0,
    pin_memory: bool = False,
    return_test: bool = True,
    seed: int = 42,
    drop_last: bool = True,
    expected_tout: int = 2,
    expected_cdec: Optional[int] = None,
    *,
    include_fires: Optional[List[str]] = None,
    exclude_fires: Optional[List[str]] = None,
    min_growth_per_step: int = 0,
    growth_thr: float = 0.5,
    feedback_ch: int = 0,
    out_name: str = "sequences.pt",
):
    split = load_fire_splits(split_dir)
    excl = set(exclude_fires or [])

    def _select(base_fires: List[str]) -> List[str]:
        fires = [f for f in base_fires if f not in excl]
        if include_fires is not None:
            keep = set(include_fires)
            fires = [f for f in fires if f in keep]
        return sorted(fires)

    train_fires = _select(split["train"])
    val_fires = _select(split["val"])
    test_fires = _select(split["test"])

    print("\n[splits] using FIRE-LEVEL splits from fire_splits.json")
    print(f"[splits] train_fires ({len(train_fires)}): {train_fires}")
    print(f"[splits] val_fires   ({len(val_fires)}): {val_fires}")
    print(f"[splits] test_fires  ({len(test_fires)}): {test_fires}")

    if not train_fires or not val_fires or (return_test and not test_fires):
        raise RuntimeError("One or more fire splits became empty after filters.")

    common = dict(
        seqs_root=seqs_root,
        out_name=str(out_name),
        expected_tout=int(expected_tout),
        expected_cdec=None if expected_cdec is None else int(expected_cdec),
        min_growth_per_step=int(min_growth_per_step),
        growth_thr=float(growth_thr),
        feedback_ch=int(feedback_ch),
    )

    train_set = WindowSequencesDataset(include_fires=train_fires, exclude_fires=None, **common)
    val_set = WindowSequencesDataset(include_fires=val_fires, exclude_fires=None, **common)

    if train_set.expected_cdec != val_set.expected_cdec:
        raise RuntimeError("Train/val C_dec mismatch.")
    if train_set.encoder_fire_channel_idx != val_set.encoder_fire_channel_idx:
        raise RuntimeError("Train/val encoder_fire_channel_idx mismatch.")
    if train_set.decoder_fire_slot != val_set.decoder_fire_slot:
        raise RuntimeError("Train/val decoder_fire_slot mismatch.")

    train_loader = DataLoader(
        train_set,
        batch_size=int(batch_size),
        shuffle=False,
        sampler=ShardGroupedSampler(train_set, shuffle_shards=True, shuffle_within_shard=True, seed=seed),
        collate_fn=collate_fn,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=(int(num_workers) > 0),
        drop_last=bool(drop_last),
    )

    val_loader = DataLoader(
        val_set,
        batch_size=int(batch_size),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=(int(num_workers) > 0),
    )

    if not bool(return_test):
        return train_loader, val_loader

    test_set = WindowSequencesDataset(include_fires=test_fires, exclude_fires=None, **common)

    if train_set.expected_cdec != test_set.expected_cdec:
        raise RuntimeError("Train/test C_dec mismatch.")
    if train_set.encoder_fire_channel_idx != test_set.encoder_fire_channel_idx:
        raise RuntimeError("Train/test encoder_fire_channel_idx mismatch.")
    if train_set.decoder_fire_slot != test_set.decoder_fire_slot:
        raise RuntimeError("Train/test decoder_fire_slot mismatch.")

    test_loader = DataLoader(
        test_set,
        batch_size=int(batch_size),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=(int(num_workers) > 0),
    )
    return train_loader, val_loader, test_loader


# =========================================================
# INTERNAL LOOP
# =========================================================

__all__ = [
    "_list_sequence_files",
    "_get_fire_name_from_item",
    "_standardize_item_to_internal",
    "_infer_tout_from_item",
    "_infer_cdec_from_item",
    "_resolve_item_encoder_fire_idx",
    "_passes_growth_filter",
    "WindowSequencesDataset",
    "collate_fn",
    "ShardGroupedSampler",
    "load_fire_splits",
    "get_dataloaders",
]
