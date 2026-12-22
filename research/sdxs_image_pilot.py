"""Original-data prep and offline preflight for the HAL SDXS geometric pilot."""
import argparse
import hashlib
import json
import math
import random
import struct
import zlib
from pathlib import Path

BASE = ("IDKiro/sdxs-512-dreamshaper", "76f720262bb051da75666b22c902a78c8e16c763")
TAESD = ("madebyollin/taesd", "614f76814bbe30edbe2e627ace1c2234c81a2c0e")
SIGMA = 14.614646911621094
TIMESTEP = 999
SIDE = 512
LATENT = (1, 4, 64, 64)
CONDITION = (1, 77, 768)
SEEDS = (42, 137)
SHAPES = ("circle", "square", "triangle")
NAMES = ("coral", "teal", "mustard", "violet", "indigo", "leaf green")
COLORS = ((212, 77, 68), (27, 109, 111), (218, 170, 57), (125, 81, 145), (50, 66, 127), (72, 112, 69))
SCHEMA = "hal-original-shapes/1"
RIGHTS = {
    "origin": "New programmatic geometric images and captions from this file.",
    "scope": "HAL internal pilot, no external images, brands, human faces, or user records.",
    "release": "Maintainer rights review required before adding external training content or distributing a derivative.",
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_cases():
    # Use distinct shape/color/count combinations across splits; holdouts are
    # not variations of training images or reused captions.
    cases = []
    for i in range(16):
        cases.append((i, "train", (i % 3, i % 5, i % 2 + 1), ((i + 1) % 3, 5, (i + 1) % 2 + 1)))
    for j in range(4):
        cases.append((j + 16, "heldout", ((j + 2) % 3, 5, j % 2 + 1), (j % 3, j, j % 2 + 1)))
    return cases


def caption(shape):
    kind, color, count = shape
    word = SHAPES[kind] + ("s" if count > 1 else "")
    return f"{'one' if count == 1 else 'two'} {NAMES[color]} {word}"


def paint(case):
    sample, _, left, right = case
    rng = random.Random(7100 + sample)
    pixels = bytearray(bytes((241, 233, 214)) * SIDE * SIDE)
    for col, group in enumerate((left, right)):
        kind, color, count = group
        rgb = bytes(COLORS[color])
        center_x = 139 + 234 * col + rng.randint(-9, 9)
        radius = 62 if count == 1 else 46
        centers = [256] if count == 1 else [179, 333]
        for cy in centers:
            cy += rng.randint(-11, 11)
            for y in range(-radius, radius + 1):
                span = (math.isqrt(radius**2 - y**2) if kind == 0 else
                        radius if kind == 1 else (y + radius) * radius // (radius * 2))
                start = (SIDE * (cy + y) + center_x - span) * 3
                pixels[start:start + (2 * span + 1) * 3] = rgb * (2 * span + 1)
    raw = b"".join(b"\0" + pixels[i:i + SIDE * 3] for i in range(0, len(pixels), SIDE * 3))
    def chunk(kind, content):
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", SIDE, SIDE, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def row_for(case):
    i, split, left, right = case
    return {"id": f"hal-geometry-{i:02d}", "split": split, "path": f"{split}/hal-geometry-{i:02d}.png",
            "caption": f"{caption(left)} to the left of {caption(right)}, flat shapes on cream, no letters.",
            "sha256": digest(paint(case))}


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    for split in ("train", "heldout"):
        (root / split).mkdir()
    rows = []
    for case in make_cases():
        row = row_for(case)
        (root / row["path"]).write_bytes(paint(case))
        rows.append(row)
    write_json(root / "dataset.json", {"schema": SCHEMA, "rights": RIGHTS, "records": rows})
    return rows


def validate_dataset(root):
    manifest = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    expected = {"schema": SCHEMA, "rights": RIGHTS, "records": [row_for(c) for c in make_cases()]}
    if manifest != expected:
        raise ValueError("Dataset is not the exact generated HAL pilot; rights and split cannot be inherited.")
    rows = manifest["records"]
    if len({r["caption"] for r in rows}) != len(rows) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate samples or captions across the pilot.")
    for row in rows:
        path = root / row["path"]
        if path.is_symlink() or root.resolve() not in path.resolve().parents:
            raise ValueError("Fixture must be a local non-linked PNG.")
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", data[16:24]) != (SIDE, SIDE):
            raise ValueError(f"Invalid fixture image: {row['id']}")
        if digest(data) != row["sha256"]:
            raise ValueError(f"Altered fixture image: {row['id']}")
    return rows


def portable_noise(seed):
    # HAL browser's LCG / Box–Muller, rounded once to little-endian float32.
    state = seed & 0xffffffff
    def uniform():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return (state + 0.5) / 4294967296
    return b"".join(struct.pack("<f", math.sqrt(-2 * math.log(uniform())) * math.cos(2 * math.pi * uniform()))
                    for _ in range(math.prod(LATENT)))


def portable_start_latent(seed):
    return b"".join(struct.pack("<f", SIGMA * epsilon) for (epsilon,) in struct.iter_unpack("<f", portable_noise(seed)))


def euler_scalars(clean, epsilon):
    """The noise coordinate, scaled input, and zero-sigma update; not a training simulation."""
    noisy = clean + SIGMA * epsilon
    return noisy, noisy / math.sqrt(1 + SIGMA**2), noisy - SIGMA * epsilon


def blind_pairs(rows, rng=random.SystemRandom()):
    pair_rows, private = [], {}
    for r in rows:
        if r["split"] != "heldout":
            continue
        for seed in SEEDS:
            identifier = f"{r['id']}-{seed}"
            pair_rows.append({"id": identifier, "prompt": r["caption"], "seed": seed,
                              "left": identifier + "/A.png", "right": identifier + "/B.png",
                              "noise_f32le_sha256": digest(portable_noise(seed)),
                              "initial_latent_sha256": digest(portable_start_latent(seed))})
            private[identifier] = rng.choice(("A", "B"))
    return pair_rows, private


def dry_run(root):
    records = validate_dataset(root)
    pair_rows, _ = blind_pairs(records)
    if any(not math.isclose(euler_scalars(x, e)[2], x, abs_tol=1e-12) for x,e in ((0.3,0.7),(-0.8,1.2),(0.,-2.))):
        raise ValueError("Euler target did not reconstruct its clean latent.")
    return {"status": "offline-pilot-validated-not-trained", "train": sum(r["split"] == "train" for r in records),
            "heldout": sum(r["split"] == "heldout" for r in records), "comparison_pairs": len(pair_rows),
            "training_seed": 7100, "eval_noise": [{"seed": s, "noise_sha256": digest(portable_noise(s)),
                                                   "initial_latent_sha256": digest(portable_start_latent(s))} for s in SEEDS],
            "base": BASE, "vae": TAESD, "timestep": TIMESTEP, "sigma": SIGMA,
            "latent": LATENT, "text_condition": CONDITION, "model_bytes_read": 0, "downloads": 0,
            "objective": "Experimental fixed-timestep epsilon MSE on TAESD latents; not SDXS score distillation."}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True, dest="mode")
    for name in ("prepare", "dry-run"):
        modes.add_parser(name).add_argument("dataset", type=Path)
    train = modes.add_parser("fit", help="Separate opt-in, local CUDA and pre-provisioned checkpoints only.")
    train.add_argument("dataset", type=Path)
    train.add_argument("lock", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--steps", type=int, choices=range(1, 129), metavar="1..128", default=48)
    train.add_argument("--execute", action="store_true")
    train.add_argument("--rights-reviewed", action="store_true")
    args = p.parse_args(argv)
    try:
        if args.mode == "prepare":
            prepare(args.dataset)
        if args.mode != "fit":
            print(json.dumps(dry_run(args.dataset), indent=2))
            return
        if not args.execute or not args.rights_reviewed:
            raise ValueError("Fit disabled. Explicit separate --execute and --rights-reviewed are required.")
        from sdxs_image_fit import run
        run(args.dataset, args.lock, args.output, args.steps, execute=args.execute, rights_reviewed=args.rights_reviewed)
    except (ValueError, OSError, RuntimeError) as err:
        p.exit(2, f"HAL SDXS pilot: {err}\n")


if __name__ == "__main__":
    main()
