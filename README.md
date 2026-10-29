# Football AI

Analyzes a football match video: detects players, goalkeepers, referees and the ball, tracks players, splits them into teams and draws a 2D radar of the pitch.

![demo](assets/demo.gif)

It builds on [roboflow/sports](https://github.com/roboflow/sports) (MIT) and its pretrained YOLOv8 models, trained on broadcast footage (DFL Bundesliga dataset). Team colors are learned per video, and the pitch homography is re-estimated every frame from 32 keypoints, so camera movement is handled.

## Setup and usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./setup.sh   # downloads the 3 pretrained models and a demo clip into data/
python main.py --source data/demo.mp4 --target out.mp4 --mode RADAR
```

The device is picked automatically (Apple MPS, CUDA or CPU). Modes:

| Mode | Output |
|---|---|
| `PLAYER_DETECTION` | boxes around players, goalkeepers, referees, ball |
| `PLAYER_TRACKING` | persistent player IDs (ByteTrack) |
| `BALL_DETECTION` | ball trail, tiled inference for the small ball |
| `PITCH_DETECTION` | 32 pitch keypoints |
| `TEAM_CLASSIFICATION` | players colored by team |
| `RADAR` | everything combined, with a 2D minimap |

## Team classification

Crops of every detected player (one frame in 60) are embedded with SigLIP, reduced to 3D with UMAP and split into 2 clusters with KMeans. Goalkeepers wear a different kit, so they join the nearest team centroid on the pitch. The classifier is fitted on the video itself, so it adapts to each match's kits and lighting.

## Match stats

```bash
python stats.py --source data/clip5s.mp4 --output player_stats.csv
```

Distance and average speed per tracked player, and ball possession per team (nearest player within 3 m), computed from pitch positions in meters. The output is a CSV.

## Limits

The models were trained on broadcast footage, so detection can drop on amateur matches or phone recordings. In that case, fine-tune the weights on 100 to 200 of your own frames with the notebooks in [roboflow/sports](https://github.com/roboflow/sports), then replace the `.pt` files in `data/`. RADAR needs a wide camera angle with visible pitch lines. Cut a short clip first (`ffmpeg -i match.mp4 -t 30 -c copy clip.mp4`) because processing is slow on a laptop.
