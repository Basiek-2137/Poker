from datetime import datetime
import json
from pathlib import Path

import cv2


ARCHIVE_DIR = Path("recordings")


def normalize_stream_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        raise ValueError("Adres URL strumienia Wi-Fi nie moze byc pusty.")
    return url


def analyze_frame(frame, frame_index: int):
    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return preview


def create_session_dir():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = ARCHIVE_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_id, session_dir, session_dir / "recording.mp4"


def create_writer(video_path: Path, fps: float, width: int, height: int):
    safe_fps = fps if fps and fps > 1.0 else 20.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(video_path), fourcc, safe_fps, (width, height))


def list_archive(archive_dir: Path = ARCHIVE_DIR):
    if not archive_dir.exists():
        return []
    entries = []
    for item in sorted(archive_dir.iterdir(), reverse=True):
        if item.is_dir():
            meta_file = item / "session.json"
            meta = {}
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            entries.append((item.name, item, meta))
    return entries


def show_archive(archive_dir: Path = ARCHIVE_DIR):
    entries = list_archive(archive_dir)
    if not entries:
        print("Archiwum nagran jest puste.")
        return
    print("Archiwum nagran:")
    for idx, (session_id, session_dir, meta) in enumerate(entries, start=1):
        video_saved = meta.get("video_saved", False)
        analyzed_count = meta.get("analyzed_frames_count", 0)
        video_path = meta.get("video_path", "brak")
        print(
            f"{idx}. {session_id} | wideo zapisane: {video_saved} | "
            f"przeanalizowane klatki: {analyzed_count} | "
            f"plik wideo: {video_path} | folder: {session_dir}"
        )


def run_capture(raw_url: str, step: int = 5):
    if step < 1:
        raise ValueError("Krok co ktorej klatki musi wynosic co najmniej 1.")

    stream_url = normalize_stream_url(raw_url)
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise RuntimeError(f"Nie udalo sie otworzyc strumienia Wi-Fi: {stream_url}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    session_id, session_dir, video_path = create_session_dir()
    writer = None
    if width > 0 and height > 0:
        writer = create_writer(video_path, fps, width, height)

    frame_index = 0
    analyzed_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if writer is not None and writer.isOpened():
                writer.write(frame)

            if frame_index % step == 0:
                processed = analyze_frame(frame, frame_index)
                analyzed_count += 1
                cv2.imshow("Podglad analizy", processed)

            cv2.imshow("Kamera Wi-Fi na zywo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            frame_index += 1
    except KeyboardInterrupt:
        print("\nPrzerwano przetwarzanie w konsoli.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    save_choice = input("Czy zapisac pelne wideo w archiwum? [t/N]: ").strip().lower()
    video_saved = save_choice in ("t", "tak", "y", "yes")
    saved_video_path = None

    if video_saved and video_path.exists():
        saved_video_path = str(video_path)
    elif video_path.exists():
        video_path.unlink()

    metadata = {
        "session_id": session_id,
        "stream_url": stream_url,
        "step": step,
        "total_frames": frame_index,
        "analyzed_frames_count": analyzed_count,
        "video_saved": video_saved,
        "video_path": saved_video_path,
    }
    (session_dir / "session.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Sesja zapisana w: {session_dir}")


def main():
    print("1. Nowe nagranie z kamerki po Wi-Fi")
    print("2. Pokaz archiwum nagran")
    mode = input("Wybierz opcje [1/2]: ").strip()

    if mode == "2":
        show_archive()
        return

    raw_url = input("Podaj URL strumienia z telefonu (Wi-Fi): ").strip()
    raw_step = input("Co ktora klatke analizowac? [domyslnie 5]: ").strip()
    step = int(raw_step) if raw_step.isdigit() else 5
    run_capture(raw_url, step=step)


if __name__ == "__main__":
    main()