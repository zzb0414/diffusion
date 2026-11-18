"""Export the usable fastMRI prostate DWI exams (PQC verdict test_eligible or training_only) as a dataset ready for
the denoising code, in the ASL layout: (Nx, Ny, slices, repetitions) complex64, one file per b-value and direction.

Per exam folder OUT/dataset/AXDIFF_NNN/: b1000x/y/z.npy (100, 100, 30, 12), b50x/y/z.npy (.., 4), b0.npy (.., 2).
Processing = PQC preprocessing: each average's low-resolution phase removed (Gaussian sigma 4 px on the complex
image), then the authors' flip + centre crop to 100x100. The raw complex recon (recon/AXDIFF_NNN.npy, full FOV, phase
untouched) is kept, so another phase treatment can be exported later. Writes OUT/dataset/manifest.json (role, QC
verdict and reasons, shapes, sha256). Idempotent: an existing exam folder with matching hashes is skipped.
"""
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from recon import IDX                                              # noqa: E402
from qc import dephase                                             # noqa: E402

OUT = r"E:\data\python\diffusion\prostate"
KEYS = ["b0", "b50x", "b50y", "b50z", "b1000x", "b1000y", "b1000z"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    with open(os.path.join(OUT, "pqc_summary.json"), encoding="utf-8") as f:
        S = json.load(f)
    man_p = os.path.join(OUT, "dataset", "manifest.json")
    man = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else {}
    for e, r in S["exams"].items():
        if r["verdict"] == "aside":
            continue
        d = os.path.join(OUT, "dataset", f"AXDIFF_{e}"); os.makedirs(d, exist_ok=True)
        if e in man and all(os.path.exists(os.path.join(d, k + ".npy")) and sha(os.path.join(d, k + ".npy")) == man[e]["sha256"][k]
                            for k in KEYS):
            continue
        img = np.load(os.path.join(OUT, "recon", f"AXDIFF_{e}.npy"), mmap_mode="r")
        ent = {"role": r["verdict"], "qc_reasons": r["reasons"], "shape": {}, "sha256": {},
               "processing": "per-average low-res phase removal (sigma 4 px) + authors' flip/centre crop 100x100",
               "source": f"recon/AXDIFF_{e}.npy"}
        for k in KEYS:
            x = np.moveaxis(dephase(np.asarray(img[IDX[k]])), (0, 1), (-1, -2)).astype(np.complex64)   # (100,100,S,n)
            p = os.path.join(d, k + ".npy"); np.save(p, x)
            ent["shape"][k] = list(x.shape); ent["sha256"][k] = sha(p)
        man[e] = ent
        with open(man_p, "w", encoding="utf-8") as f:
            json.dump(man, f, indent=1)
        print(f"exam {e}: {r['verdict']}", flush=True)
    print("roles:", {v: sum(m["role"] == v for m in man.values()) for v in ("test_eligible", "training_only")})


if __name__ == "__main__":
    main()
