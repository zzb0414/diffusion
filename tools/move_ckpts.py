"""Move model checkpoints (runs/**/ckpt/) off OneDrive to E:, leaving a directory junction in place (2026-11-17).

Code and text results stay in the repository; heavy, git-ignored weights live under DATA_ROOT with the same relative
path, so every script that reads runs/<...>/ckpt/<file>.pkl keeps working unchanged through the junction.

Per ckpt folder (resumable; a folder that is already a junction is skipped):
  1. copy to DATA_ROOT/<rel path> (an existing complete copy is reused);
  2. verify: same file names, same byte sizes;
  3. rename the original to ckpt.__old, create the junction, verify again through the junction;
  4. delete ckpt.__old.
Each move is appended to DATA_ROOT/MOVED_MANIFEST.jsonl (rel path, files, bytes, time).

    python tools/move_ckpts.py --dry            # list what would move
    python tools/move_ckpts.py --limit 1        # move one folder (test)
    python tools/move_ckpts.py                  # move the rest
"""
import os, sys, json, time, shutil, argparse, subprocess, stat

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = r"E:\data\python\diffusion"


def is_junction(p):
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    return bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def listing(d):
    return {f: os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))}


def remove_old(old):
    """Delete the original folder after the junction is verified. OneDrive marks folders read-only and may hold a
    handle for a moment, so clear the attribute and retry; a folder that still resists is left for a final sweep."""
    def onexc(fn, path, _):
        os.chmod(path, stat.S_IWRITE)
        fn(path)
    for attempt in range(5):
        try:
            shutil.rmtree(old, onexc=onexc)
            return
        except OSError:
            time.sleep(2)
    print(f"  note: could not remove {old} yet (left for a final sweep)", flush=True)


def ckpt_dirs(root):
    out = []
    for dp, dns, _ in os.walk(root):
        for dn in list(dns):
            p = os.path.join(dp, dn)
            if dn == "ckpt":
                out.append(p); dns.remove(dn)          # do not descend into ckpt
            elif is_junction(p) or dn.endswith(".__old"):
                dns.remove(dn)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    todo = [p for p in ckpt_dirs(os.path.join(REPO, "runs")) if not is_junction(p)]
    done_j = [p for p in ckpt_dirs(os.path.join(REPO, "runs")) if is_junction(p)]
    tot = sum(sum(listing(p).values()) for p in todo)
    print(f"{len(todo)} ckpt folders to move ({tot / 1e9:.1f} GB); {len(done_j)} already junctions", flush=True)
    if a.dry:
        for p in todo[:20]:
            print("  ", os.path.relpath(p, REPO))
        return
    os.makedirs(DATA_ROOT, exist_ok=True)
    man = open(os.path.join(DATA_ROOT, "MOVED_MANIFEST.jsonl"), "a", encoding="utf-8")
    for n, src in enumerate(todo[:a.limit or None], 1):
        rel = os.path.relpath(src, REPO)
        dst = os.path.join(DATA_ROOT, rel)
        want = listing(src)
        if not (os.path.isdir(dst) and listing(dst) == want):
            if os.path.isdir(dst):
                shutil.rmtree(dst)                    # incomplete copy from an interrupted run
            shutil.copytree(src, dst)
        assert listing(dst) == want, f"copy mismatch {rel}"
        old = src + ".__old"
        os.rename(src, old)
        r = subprocess.run(["cmd", "/c", "mklink", "/J", src, dst], capture_output=True, text=True)
        if r.returncode != 0 or listing(src) != want:
            if is_junction(src):
                os.rmdir(src)
            os.rename(old, src)
            raise SystemExit(f"junction failed for {rel}: {r.stdout} {r.stderr}")
        remove_old(old)
        man.write(json.dumps(dict(rel=rel.replace("\\", "/"), files=len(want), bytes=sum(want.values()),
                                  time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n"); man.flush()
        print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(todo)} moved {rel} ({sum(want.values()) / 1e9:.2f} GB)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
