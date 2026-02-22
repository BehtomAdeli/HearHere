import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import uuid


def run(cmd, cwd):
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "command failed").strip())
    return proc


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    inp = os.path.abspath(args.input)
    if not os.path.isdir(repo):
        raise RuntimeError(f"TalkNet repo not found: {repo}")
    if not os.path.isfile(inp):
        raise RuntimeError(f"Input clip not found: {inp}")

    demo_dir = os.path.join(repo, "demo")
    if not os.path.isdir(demo_dir):
        raise RuntimeError(f"TalkNet demo folder not found: {demo_dir}")

    clip_id = f"npc_{uuid.uuid4().hex[:10]}"
    ext = os.path.splitext(inp)[1] or ".mp4"
    target_video = os.path.join(demo_dir, clip_id + ext)
    shutil.copyfile(inp, target_video)

    try:
        run([sys.executable, "demoTalkNet.py", "--videoName", clip_id, "--videoFolder", "demo"], cwd=repo)
        pywork = os.path.join(demo_dir, clip_id, "pywork")
        tracks_path = os.path.join(pywork, "tracks.pckl")
        scores_path = os.path.join(pywork, "scores.pckl")
        if not (os.path.isfile(tracks_path) and os.path.isfile(scores_path)):
            print(json.dumps({"active": False, "reason": "missing_outputs"}))
            return

        tracks = load_pickle(tracks_path)
        scores = load_pickle(scores_path)
        if not tracks or not scores:
            print(json.dumps({"active": False, "reason": "empty_tracks"}))
            return

        best_idx = -1
        best_score = -1e9
        best_bbox = None
        for i in range(min(len(tracks), len(scores))):
            s = scores[i]
            if s is None or len(s) == 0:
                continue
            tail = s[-5:] if len(s) >= 5 else s
            mean_tail = float(sum(tail) / len(tail))
            if mean_tail > best_score:
                best_score = mean_tail
                best_idx = i
                t = tracks[i]["track"]["bbox"]
                if len(t) > 0:
                    b = t[-1]
                    best_bbox = {
                        "x1": float(b[0]),
                        "y1": float(b[1]),
                        "x2": float(b[2]),
                        "y2": float(b[3]),
                    }

        if best_idx < 0:
            print(json.dumps({"active": False, "reason": "no_scores"}))
            return

        center = None
        if best_bbox:
            center = {
                "x": (best_bbox["x1"] + best_bbox["x2"]) / 2.0,
                "y": (best_bbox["y1"] + best_bbox["y2"]) / 2.0,
            }

        print(
            json.dumps(
                {
                    "active": best_score >= 0,
                    "label": f"talknet_track_{best_idx}",
                    "score": best_score,
                    "bbox": best_bbox,
                    "center": center,
                }
            )
        )
    finally:
        try:
            os.remove(target_video)
        except Exception:
            pass
        try:
            shutil.rmtree(os.path.join(demo_dir, clip_id), ignore_errors=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
