# Football AI

Computer vision pipeline that analyzes any football match video: player, goalkeeper,
referee and ball detection, player tracking, automatic team classification, and a 2D
tactical radar projected from broadcast footage.

![demo](assets/demo.gif)

Built on top of [roboflow/sports](https://github.com/roboflow/sports) (MIT) and its
pretrained YOLOv8 models. Works on any match because nothing is match-specific:

- Detection models were trained on varied broadcast footage (DFL Bundesliga dataset).
- Team colors are learned per video with SigLIP embeddings + UMAP + KMeans, never hardcoded.
- The pitch homography is re-estimated every frame from 32 keypoints, so any camera angle works.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./setup.sh   # downloads the 3 pretrained models + a demo clip into data/
```

## Usage

```bash
python main.py --source data/demo.mp4 --target out.mp4 --mode PLAYER_DETECTION
```

`--source` accepts any football video (broadcast clip, phone recording of a TV, etc.).
Device is auto-detected (Apple MPS, CUDA, or CPU).

| Mode | What it does |
|------|--------------|
| `PLAYER_DETECTION` | Boxes around players, goalkeepers, referees, ball |
| `PLAYER_TRACKING` | Persistent player IDs across frames (ByteTrack) |
| `BALL_DETECTION` | Ball trail with motion buffer (tiled inference for the small ball) |
| `PITCH_DETECTION` | 32 pitch keypoints (lines and conics intersections) |
| `TEAM_CLASSIFICATION` | Players colored by team, learned automatically from the video |
| `RADAR` | Everything combined: 2D top-view minimap overlaid on the footage |

## How team classification generalizes

1. Sample frames from the video (1 every 60), crop every detected player.
2. Embed crops with SigLIP (vision-language model, captures jersey appearance).
3. UMAP reduces embeddings to 3D, KMeans splits them into 2 clusters = 2 teams.
4. Goalkeepers (different jersey) are assigned to the nearest team centroid on the pitch.

Since the classifier is fitted on the video itself at runtime, it adapts to any pair of
kits, any league, any lighting.

## Match stats

`stats.py` builds on the same pipeline to produce analytics from the projected pitch
positions (real-world meters, not pixels):

```bash
python stats.py --source data/clip5s.mp4 --output player_stats.csv
```

- Distance covered and average speed per tracked player
- Ball possession per team (nearest player to the ball within 3 m)
- CSV output for further analysis

## If the pretrained models fail on your footage

The models were trained on broadcast footage (DFL Bundesliga). On amateur matches,
phone recordings, or unusual camera angles, detection quality can drop. The fix is
fine-tuning on your own frames, no GPU needed locally:

1. Extract frames from your video: `ffmpeg -i match.mp4 -vf fps=1 frames/img_%04d.jpg`
2. Upload to [Roboflow](https://roboflow.com), use AI auto-annotation (Auto Label) to
   box players/ball/referees without manual drawing. Start small: 100-200 frames.
3. Train on Google Colab free GPU with the official notebooks from
   [roboflow/sports](https://github.com/roboflow/sports#-datasets), starting from the
   pretrained weights (transfer learning), not from scratch.
4. Replace the `.pt` files in `data/` with your fine-tuned ones. Nothing else changes.

## Tips for your own videos

- Cut a short clip first (processing is ~1-3 fps on Apple Silicon):
  `ffmpeg -i match.mp4 -t 30 -c copy clip.mp4`
- Broadcast-style wide camera angles work best for RADAR (keypoints need visible pitch lines).
- For long videos, run on Google Colab with a GPU (same code, `--device cuda`).

## Official Roboflow notebooks (all run on Colab free GPU)

- [football-ai.ipynb](https://colab.research.google.com/github/roboflow/notebooks/blob/main/notebooks/football-ai.ipynb): the full inference pipeline (same as main.py)
- [train_player_detector](https://colab.research.google.com/github/roboflow/sports/blob/main/examples/soccer/notebooks/train_player_detector.ipynb), [train_ball_detector](https://colab.research.google.com/github/roboflow/sports/blob/main/examples/soccer/notebooks/train_ball_detector.ipynb), [train_pitch_keypoint_detector](https://colab.research.google.com/github/roboflow/sports/blob/main/examples/soccer/notebooks/train_pitch_keypoint_detector.ipynb): fine-tuning (see section above)
