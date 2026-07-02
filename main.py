"""Football AI: player/ball/pitch detection, tracking, team classification, radar.

Works on any football match video. Adapted from roboflow/sports (MIT).

Usage:
    python main.py --source data/demo.mp4 --target out.mp4 --mode PLAYER_DETECTION
"""
import argparse
import os
from enum import Enum
from typing import Iterator, List

import numpy as np
import supervision as sv
import torch
from tqdm import tqdm
from ultralytics import YOLO

from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.ball import BallTracker, BallAnnotator
from sports.common.team import TeamClassifier
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
PLAYER_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-player-detection.pt')
PITCH_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-pitch-detection.pt')
BALL_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-ball-detection.pt')

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

STRIDE = 60
CONFIG = SoccerPitchConfiguration()

COLORS = ['#FF1493', '#00BFFF', '#FF6347', '#FFD700']
VERTEX_LABEL_ANNOTATOR = sv.VertexLabelAnnotator(
    color=[sv.Color.from_hex(color) for color in CONFIG.colors],
    text_color=sv.Color.from_hex('#FFFFFF'),
    border_radius=5,
    text_thickness=1,
    text_scale=0.5,
    text_padding=5,
)
BOX_ANNOTATOR = sv.BoxAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
ELLIPSE_ANNOTATOR = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
BOX_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
)
ELLIPSE_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
    text_position=sv.Position.BOTTOM_CENTER,
)


class Mode(Enum):
    PITCH_DETECTION = 'PITCH_DETECTION'
    PLAYER_DETECTION = 'PLAYER_DETECTION'
    BALL_DETECTION = 'BALL_DETECTION'
    PLAYER_TRACKING = 'PLAYER_TRACKING'
    TEAM_CLASSIFICATION = 'TEAM_CLASSIFICATION'
    RADAR = 'RADAR'


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def get_crops(frame: np.ndarray, detections: sv.Detections) -> List[np.ndarray]:
    return [sv.crop_image(frame, xyxy) for xyxy in detections.xyxy]


def resolve_goalkeepers_team_id(
    players: sv.Detections,
    players_team_id: np.array,
    goalkeepers: sv.Detections
) -> np.ndarray:
    """Assign each goalkeeper to the team whose centroid is closest."""
    goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    team_0_centroid = players_xy[players_team_id == 0].mean(axis=0)
    team_1_centroid = players_xy[players_team_id == 1].mean(axis=0)
    goalkeepers_team_id = []
    for goalkeeper_xy in goalkeepers_xy:
        dist_0 = np.linalg.norm(goalkeeper_xy - team_0_centroid)
        dist_1 = np.linalg.norm(goalkeeper_xy - team_1_centroid)
        goalkeepers_team_id.append(0 if dist_0 < dist_1 else 1)
    return np.array(goalkeepers_team_id)


def render_radar(
    detections: sv.Detections,
    keypoints: sv.KeyPoints,
    color_lookup: np.ndarray
) -> np.ndarray:
    mask = (keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)
    if keypoints.confidence is not None:
        mask &= keypoints.confidence[0] > 0.5
    transformer = ViewTransformer(
        source=keypoints.xy[0][mask].astype(np.float32),
        target=np.array(CONFIG.vertices)[mask].astype(np.float32)
    )
    xy = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    transformed_xy = transformer.transform_points(points=xy)

    radar = draw_pitch(config=CONFIG)
    for team in range(4):
        radar = draw_points_on_pitch(
            config=CONFIG, xy=transformed_xy[color_lookup == team],
            face_color=sv.Color.from_hex(COLORS[team]), radius=20, pitch=radar)
    return radar


def run_pitch_detection(source: str, device: str) -> Iterator[np.ndarray]:
    pitch_detection_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    for frame in sv.get_video_frames_generator(source_path=source):
        result = pitch_detection_model(frame, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)
        annotated_frame = VERTEX_LABEL_ANNOTATOR.annotate(
            frame.copy(), keypoints, CONFIG.labels)
        yield annotated_frame


def run_player_detection(source: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    for frame in sv.get_video_frames_generator(source_path=source):
        result = player_detection_model(frame, imgsz=1280, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        annotated_frame = BOX_ANNOTATOR.annotate(frame.copy(), detections)
        annotated_frame = BOX_LABEL_ANNOTATOR.annotate(annotated_frame, detections)
        yield annotated_frame


def run_ball_detection(source: str, device: str) -> Iterator[np.ndarray]:
    ball_detection_model = YOLO(BALL_DETECTION_MODEL_PATH).to(device=device)
    ball_tracker = BallTracker(buffer_size=20)
    ball_annotator = BallAnnotator(radius=6, buffer_size=10)

    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = ball_detection_model(image_slice, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    slicer = sv.InferenceSlicer(
        callback=callback,
        overlap_filter_strategy=sv.OverlapFilter.NONE,
        slice_wh=(640, 640),
    )

    for frame in sv.get_video_frames_generator(source_path=source):
        detections = slicer(frame).with_nms(threshold=0.1)
        detections = ball_tracker.update(detections)
        yield ball_annotator.annotate(frame.copy(), detections)


def run_player_tracking(source: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    for frame in sv.get_video_frames_generator(source_path=source):
        result = player_detection_model(frame, imgsz=1280, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)
        labels = [str(tracker_id) for tracker_id in detections.tracker_id]
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(frame.copy(), detections)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels=labels)
        yield annotated_frame


def fit_team_classifier(source: str, device: str, model: YOLO) -> TeamClassifier:
    """Collect player crops across the video and fit the team classifier.

    This is what makes the pipeline work on any match: team colors are
    learned per video (SigLIP embeddings + UMAP + KMeans), never hardcoded.
    """
    crops = []
    frame_generator = sv.get_video_frames_generator(source_path=source, stride=STRIDE)
    for frame in tqdm(frame_generator, desc='collecting crops'):
        result = model(frame, imgsz=1280, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        crops += get_crops(frame, detections[detections.class_id == PLAYER_CLASS_ID])
    team_classifier = TeamClassifier(device=device)
    team_classifier.fit(crops)
    return team_classifier


def classify_frame(frame, detections, team_classifier):
    players = detections[detections.class_id == PLAYER_CLASS_ID]
    players_team_id = team_classifier.predict(get_crops(frame, players))
    goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
    goalkeepers_team_id = resolve_goalkeepers_team_id(
        players, players_team_id, goalkeepers)
    referees = detections[detections.class_id == REFEREE_CLASS_ID]
    detections = sv.Detections.merge([players, goalkeepers, referees])
    color_lookup = np.array(
        players_team_id.tolist() +
        goalkeepers_team_id.tolist() +
        [REFEREE_CLASS_ID] * len(referees)
    )
    # tracker_id is None on early frames, before ByteTrack confirms any track
    tracker_ids = detections.tracker_id if detections.tracker_id is not None else []
    labels = [str(tracker_id) for tracker_id in tracker_ids]
    return detections, color_lookup, labels


def run_team_classification(source: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    team_classifier = fit_team_classifier(source, device, player_detection_model)

    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    for frame in sv.get_video_frames_generator(source_path=source):
        result = player_detection_model(frame, imgsz=1280, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)
        detections, color_lookup, labels = classify_frame(
            frame, detections, team_classifier)
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(
            frame.copy(), detections, custom_color_lookup=color_lookup)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels, custom_color_lookup=color_lookup)
        yield annotated_frame


def run_radar(source: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    pitch_detection_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    team_classifier = fit_team_classifier(source, device, player_detection_model)

    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    for frame in sv.get_video_frames_generator(source_path=source):
        result = pitch_detection_model(frame, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)
        result = player_detection_model(frame, imgsz=1280, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)
        detections, color_lookup, labels = classify_frame(
            frame, detections, team_classifier)

        annotated_frame = ELLIPSE_ANNOTATOR.annotate(
            frame.copy(), detections, custom_color_lookup=color_lookup)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels, custom_color_lookup=color_lookup)

        h, w, _ = frame.shape
        radar = render_radar(detections, keypoints, color_lookup)
        radar = sv.resize_image(radar, (w // 2, h // 2))
        radar_h, radar_w, _ = radar.shape
        rect = sv.Rect(
            x=w // 2 - radar_w // 2,
            y=h - radar_h,
            width=radar_w,
            height=radar_h
        )
        annotated_frame = sv.draw_image(annotated_frame, radar, opacity=0.5, rect=rect)
        yield annotated_frame


RUNNERS = {
    Mode.PITCH_DETECTION: run_pitch_detection,
    Mode.PLAYER_DETECTION: run_player_detection,
    Mode.BALL_DETECTION: run_ball_detection,
    Mode.PLAYER_TRACKING: run_player_tracking,
    Mode.TEAM_CLASSIFICATION: run_team_classification,
    Mode.RADAR: run_radar,
}


def main(source: str, target: str, device: str, mode: Mode) -> None:
    frame_generator = RUNNERS[mode](source=source, device=device)
    video_info = sv.VideoInfo.from_video_path(source)
    with sv.VideoSink(target, video_info) as sink:
        for frame in tqdm(frame_generator, total=video_info.total_frames, desc=mode.value):
            sink.write_frame(frame)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Football AI on any match video')
    parser.add_argument('--source', type=str, required=True, help='input match video')
    parser.add_argument('--target', type=str, required=True, help='output annotated video')
    parser.add_argument('--device', type=str, default=pick_device())
    parser.add_argument('--mode', type=Mode, default=Mode.PLAYER_DETECTION,
                        choices=list(Mode))
    args = parser.parse_args()
    main(args.source, args.target, args.device, Mode(args.mode))
