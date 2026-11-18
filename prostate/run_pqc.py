"""PQC driver: stream-unpack the fastMRI prostate DWI archives, reconstruct and QC every exam, delete its h5.

Archives (gzip, named .tar) in ARCH are read as streams; each .h5 member is written to STAGE and handed to a worker
pool (recon.recon_exam + qc.qc_exam). An exam's h5 is deleted once its recon is saved and passes validation
(PQC rule); otherwise it is kept and logged. Back-pressure: at most MAX_PENDING unpacked exams on disk.
Resumable: an exam with a result JSON (no error) is skipped. Archive members are untrusted: only plain files named
file_prostate_AXDIFF_NNN.h5 are written, by basename. Log: OUT/pipeline.log (one line per event).
"""
import os, re, sys, json, time, tarfile, shutil, traceback, argparse
from concurrent.futures import ProcessPoolExecutor

ARCH = r"E:\fastMRI\data"
STAGE = r"E:\fastMRI\prostate_dwi\stage"
OUT = r"E:\data\python\diffusion\prostate"
NAME = re.compile(r"^file_prostate_AXDIFF_(\d{3})\.h5$")
VALID_MIN = {"b1000x": 0.95, "b50x": 0.98}
HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    with open(os.path.join(OUT, "pipeline.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def result_path(eid):
    return os.path.join(OUT, "qc", f"AXDIFF_{eid}.json")


def done(eid):
    p = result_path(eid)
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return "error" not in json.load(f)


def job(h5, eid):
    sys.path.insert(0, HERE)
    import recon, qc
    stem = os.path.join(OUT, "recon", f"AXDIFF_{eid}")
    res = {"exam": eid, "archive_member": os.path.basename(h5)}
    try:
        res["validation"] = recon.recon_exam(h5, stem)
        ok = all(res["validation"][k]["corr"] >= v for k, v in VALID_MIN.items())
        res["validation_pass"] = ok
        res["qc"] = qc.qc_exam(stem)
        if ok:
            os.remove(h5)
        msg = (f"exam {eid}: corr b1000x {res['validation']['b1000x']['corr']:.3f} b50x {res['validation']['b50x']['corr']:.3f}"
               f"{'' if ok else ' VALIDATION FAIL (h5 kept)'}; flagged " +
               "".join(d for d in "xyz" if res["qc"][f"b1000{d}"]["flagged"]) + f"; {res['validation']['seconds']} s recon")
    except Exception as e:                                           # incomplete file etc.
        res["error"] = f"{type(e).__name__}: {e}"; res["trace"] = traceback.format_exc()[-1500:]
        msg = f"exam {eid}: ERROR {res['error']}"
    with open(result_path(eid), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-pending", type=int, default=6)
    ap.add_argument("--archives", nargs="*", default=None, help="archive file names (default: all in ARCH)")
    a = ap.parse_args()
    for d in (STAGE, os.path.join(OUT, "recon"), os.path.join(OUT, "qc")):
        os.makedirs(d, exist_ok=True)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "2"                                          # 4 workers x 2 threads = 8 physical cores
    archives = a.archives or sorted(f for f in os.listdir(ARCH) if f.startswith("fastMRI_prostate_DIFF_IDS_"))
    log(f"START: {len(archives)} archives, {a.workers} workers")
    pending = {}
    with ProcessPoolExecutor(a.workers) as ex:
        def reap(block=False):
            while True:
                for eid, fu in list(pending.items()):
                    if fu.done():
                        log(fu.result()); del pending[eid]
                if not block or len(pending) < a.max_pending:
                    return
                time.sleep(10)
        def submit(path, eid):
            if eid not in pending:
                pending[eid] = ex.submit(job, path, eid)
        for f in os.listdir(STAGE):                                  # leftovers from an earlier run
            m = NAME.match(f)
            if m and not done(m.group(1)):
                submit(os.path.join(STAGE, f), m.group(1))
        for arc in archives:
            log(f"archive {arc}: unpacking")
            n = 0
            try:
                with tarfile.open(os.path.join(ARCH, arc), "r|gz") as tf:
                    for mem in tf:
                        base = os.path.basename(mem.name); m = NAME.match(base)
                        if not mem.isfile() or not m:
                            continue
                        eid = m.group(1); dst = os.path.join(STAGE, base)
                        if done(eid) or eid in pending:
                            continue
                        if os.path.exists(dst) and os.path.getsize(dst) == mem.size:
                            submit(dst, eid); n += 1; continue
                        reap(block=True)
                        src = tf.extractfile(mem)
                        with open(dst + ".part", "wb") as o:
                            shutil.copyfileobj(src, o, 16 << 20)
                        if os.path.getsize(dst + ".part") != mem.size:
                            raise EOFError(f"{base} short")
                        os.replace(dst + ".part", dst)
                        submit(dst, eid); n += 1
                log(f"archive {arc}: complete, {n} exams queued")
            except (tarfile.TarError, EOFError, OSError, Exception) as e:
                log(f"archive {arc}: TRUNCATED/UNREADABLE after {n} exams ({type(e).__name__}: {e})")
                for f in os.listdir(STAGE):
                    if f.endswith(".part"):
                        os.remove(os.path.join(STAGE, f))
            reap()
        while pending:
            reap(); time.sleep(10)
    log("ALL_DONE")


if __name__ == "__main__":
    main()
