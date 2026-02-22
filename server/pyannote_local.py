import argparse
import json
import sys

import torch
from pyannote.audio import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--num-speakers", type=int, default=2)
    args = parser.parse_args()

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=args.token,
    )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    diarization = pipeline(args.input, num_speakers=args.num_speakers)
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append(
            {
                "speaker": str(speaker),
                "start": float(turn.start),
                "end": float(turn.end),
            }
        )

    sys.stdout.write(json.dumps({"segments": segments}))


if __name__ == "__main__":
    main()
