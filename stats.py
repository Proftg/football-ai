"""Match stats from tracked pitch positions: distance, speed, possession.

Usage:
    python stats.py --source data/clip5s.mp4 --output player_stats.csv
"""
import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from main import (BALL_CLASS_ID, GOALKEEPER_CLASS_ID, PLAYER_CLASS_ID,
                  CONFIG, PITCH_DETECTION_MODEL_PATH,
                  PLAYER_DETECTION_MODEL_PATH, fit_team_classifier,
                  get_crops, pick_device)
from sports.common.view import ViewTransformer

POSSESSION_RADIUS_CM = 300
# ponytail: distance sampled once per second to absorb homography jitter;
# upgrade path is temporal smoothing of keypoints if finer speeds are needed
DISTANCE_STRIDE_S = 1.0


def frame_transformer(keypoints):
    mask = (keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)
    if keypoints.confidence is not None:
        mask &= keypoints.confidence[0] > 0.5
    if mask.sum() < 4:
        return None
    return ViewTransformer(
        source=keypoints.xy[0][mask].astype(np.float32),
        target=np.array(CONFIG.vertices)[mask].astype(np.float32))


def collect(source: str, device: str):
    """One pass over the video: pitch positions per tracked player, ball, teams."""
    player_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    pitch_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    team_classifier = fit_team_classifier(source, device, player_model)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)

    positions = defaultdict(list)   # tracker_id -> [(frame_idx, x_cm, y_cm)]
    team_votes = defaultdict(list)  # tracker_id -> [team_id per frame]
    ball_track = []                 # [(frame_idx, x_cm, y_cm)]

    video_info = sv.VideoInfo.from_video_path(source)
    frames = sv.get_video_frames_generator(source_path=source)
    for frame_idx, frame in enumerate(tqdm(frames, total=video_info.total_frames,
                                           desc='collecting positions')):
        keypoints = sv.KeyPoints.from_ultralytics(
            pitch_model(frame, verbose=False)[0])
        transformer = frame_transformer(keypoints)
        if transformer is None:
            continue

        detections = sv.Detections.from_ultralytics(
            player_model(frame, imgsz=1280, verbose=False)[0])

        balls = detections[detections.class_id == BALL_CLASS_ID]
        if len(balls) > 0:
            xy = transformer.transform_points(
                balls.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
            ball_track.append((frame_idx, *xy[0]))

        tracked = tracker.update_with_detections(
            detections[np.isin(detections.class_id,
                               [PLAYER_CLASS_ID, GOALKEEPER_CLASS_ID])])
        players = tracked[tracked.class_id == PLAYER_CLASS_ID]
        if len(players) == 0:
            continue
        teams = team_classifier.predict(get_crops(frame, players))
        xy = transformer.transform_points(
            players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
        for tid, team, pos in zip(players.tracker_id, teams, xy):
            positions[tid].append((frame_idx, *pos))
            team_votes[tid].append(int(team))

    return positions, team_votes, ball_track, video_info.fps


def player_stats(positions, team_votes, fps):
    stride = max(1, int(fps * DISTANCE_STRIDE_S))
    rows = []
    for tid, track in positions.items():
        team = Counter(team_votes[tid]).most_common(1)[0][0]
        sampled = np.array([(f, x, y) for f, x, y in track])[::stride]
        dist_m = 0.0
        if len(sampled) > 1:
            dist_m = np.linalg.norm(
                np.diff(sampled[:, 1:], axis=0), axis=1).sum() / 100
        duration_s = (track[-1][0] - track[0][0]) / fps
        speed_kmh = dist_m / duration_s * 3.6 if duration_s > 0 else 0.0
        rows.append({'player_id': int(tid), 'team': team,
                     'seconds_tracked': round(duration_s, 1),
                     'distance_m': round(dist_m, 1),
                     'avg_speed_kmh': round(speed_kmh, 1)})
    return sorted(rows, key=lambda r: (r['team'], -r['distance_m']))


def possession(positions, team_votes, ball_track):
    by_frame = defaultdict(list)  # frame_idx -> [(x, y, team)]
    for tid, track in positions.items():
        team = Counter(team_votes[tid]).most_common(1)[0][0]
        for f, x, y in track:
            by_frame[f].append((x, y, team))
    counts = Counter()
    for f, bx, by in ball_track:
        candidates = by_frame.get(f)
        if not candidates:
            continue
        dists = [np.hypot(x - bx, y - by) for x, y, _ in candidates]
        i = int(np.argmin(dists))
        if dists[i] < POSSESSION_RADIUS_CM:
            counts[candidates[i][2]] += 1
    total = sum(counts.values())
    if total == 0:
        return None
    return {team: round(100 * n / total, 1) for team, n in counts.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Match stats from any football video')
    parser.add_argument('--source', type=str, required=True)
    parser.add_argument('--output', type=str, default='player_stats.csv')
    parser.add_argument('--device', type=str, default=pick_device())
    args = parser.parse_args()

    positions, team_votes, ball_track, fps = collect(args.source, args.device)
    rows = player_stats(positions, team_votes, fps)

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} players tracked, stats saved to {args.output}")
    for r in rows:
        print(f"  player {r['player_id']:>3} team {r['team']} | "
              f"{r['distance_m']:>6.1f} m | {r['avg_speed_kmh']:>4.1f} km/h "
              f"({r['seconds_tracked']} s)")

    poss = possession(positions, team_votes, ball_track)
    if poss:
        print(f"\npossession: " + " | ".join(
            f"team {t}: {p} %" for t, p in sorted(poss.items())))
    else:
        print("\npossession: ball not detected close enough to any player")
