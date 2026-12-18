import os
import cv2
import time
import argparse

from src.face_utils import FaceAnalyzer
from src.phone_detector import PhoneDetector
from src.seatbelt_detector import SeatbeltDetector
from src.alert_manager import AlertManager
from src.report_logger import SessionLogger
from src.utils import draw_multiline_text, put_status_panel, create_video_writer


def parse_args():
    parser = argparse.ArgumentParser(description="Smart Driver Monitoring and Safety System")
    parser.add_argument("--source", type=str, default="0",
                        help="0 for webcam, or path to video file")
    parser.add_argument("--save-video", action="store_true",
                        help="Save annotated output video")
    parser.add_argument("--output-dir", type=str, default="output",
                        help="Directory for saved snapshots and logs")
    parser.add_argument("--alarm", action="store_true",
                        help="Enable terminal beep alarm when risky event is detected")
    parser.add_argument("--phone-model", type=str, default="yolov8n.pt",
                        help="YOLO model path/name for phone detection, e.g. yolov8n.pt or a custom phone model")
    parser.add_argument("--phone-conf", type=float, default=0.30,
                        help="Minimum confidence for phone detection")
    parser.add_argument("--phone-imgsz", type=int, default=640,
                        help="YOLO inference image size; increase if the phone is small/far")
    parser.add_argument("--phone-hold-frames", type=int, default=6,
                        help="Keep phone alert active for this many frames after the last detection")
    return parser.parse_args()


def open_capture(source: str):
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    cap = open_capture(args.source)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera/video source.")

    analyzer = FaceAnalyzer()
    phone_detector = PhoneDetector(
        model_path=args.phone_model,
        conf_threshold=args.phone_conf,
        imgsz=args.phone_imgsz,
        hold_frames=args.phone_hold_frames,
    )
    seatbelt_detector = SeatbeltDetector()
    alerts = AlertManager(enable_alarm=args.alarm, snapshot_dir=os.path.join(args.output_dir, "alerts"))
    logger = SessionLogger(output_dir=args.output_dir)

    writer = None
    frame_counter = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_counter += 1
        frame = cv2.resize(frame, (640, 480))
        display = frame.copy()

        face_result = analyzer.process(display)
        phone_result = phone_detector.detect(display)
        belt_result = seatbelt_detector.detect(display)

        risk_messages = []

        if face_result["drowsy"]:
            risk_messages.append("Drowsiness Alert")
            logger.increment("drowsiness_alerts")

        if face_result["yawning"]:
            risk_messages.append("Yawning Detected")
            logger.increment("yawning_events")

        if face_result["distracted"]:
            risk_messages.append("Driver Distracted")
            logger.increment("distraction_alerts")

        if phone_result["phone_detected"]:
            risk_messages.append("Phone Usage Detected")
            logger.increment("phone_usage_events")

        if belt_result["seatbelt_missing"]:
            risk_messages.append("No Seatbelt")
            logger.increment("seatbelt_missing_events")

        if risk_messages:
            alerts.handle_event(display, risk_messages)

        elapsed = max(time.time() - start_time, 1e-6)
        fps = frame_counter / elapsed

        status_lines = [
            f"FPS: {fps:.1f}",
            f"State: {face_result['state']}",
            f"EAR: {face_result['ear']:.3f}",
            f"MAR: {face_result['mar']:.3f}",
            f"Head: {face_result['head_direction']}",
            f"Phone: {'Yes' if phone_result['phone_detected'] else 'No'}",
            f"Phone conf: {phone_result.get('confidence', 0.0):.2f}",
            f"Phone backend: {phone_result.get('backend', 'unknown')}",
            f"Seatbelt: {'Missing' if belt_result['seatbelt_missing'] else 'Detected'}",
        ]

        put_status_panel(display, status_lines)

        if risk_messages:
            draw_multiline_text(display, risk_messages, (20, 230), color=(0, 0, 255), scale=0.75, thickness=2)

        cv2.imshow("Smart Driver Monitoring System", display)

        if args.save_video:
            if writer is None:
                writer = create_video_writer(os.path.join(args.output_dir, "annotated_output.avi"), display.shape[1], display.shape[0])
            writer.write(display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            alerts.save_snapshot(display, prefix="manual")
        elif key == ord('r'):
            logger.reset()
        elif key == ord('a'):
            alerts.toggle_alarm()

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    logger.save_summary()


if __name__ == "__main__":
    main()
