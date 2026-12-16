import sys

import cv2
import numpy as np

from detector import detect_cards
from table import PLAYERS, extract_cards, find_chips, find_table, green_mask

FRAME_STEP = 3
BRIGHTNESS_CHANGE = 25
MOTION_LIMIT = 180
CHANGE_LIMIT = 60
OBSTACLE_MASK = np.ones((41, 41), np.uint8)


def table_preview(table):
    if table is None:
        return None

    small = cv2.resize(table, (200, 300), interpolation=cv2.INTER_AREA)
    # Krawędzie to zapasy graczy, a w lewym górnym rogu leży talia.
    play_area = small[35:265, :168]
    # Karta ma tu ok. 20 px szerokości. Po erozji zostaje tylko większa przeszkoda.
    covered = 255 - green_mask(play_area)
    covered[:43, :50] = 0
    if np.any(cv2.erode(covered, OBSTACLE_MASK, borderValue=0)):
        return None

    preview = cv2.cvtColor(play_area, cv2.COLOR_BGR2GRAY)
    preview[:43, :50] = 0
    return preview


def changed_pixels(first, second):
    return np.count_nonzero(cv2.absdiff(first, second) > BRIGHTNESS_CHANGE)


def is_key_frame(current, previous, last_read):
    if current is None or previous is None:
        return False
    if changed_pixels(current, previous) > MOTION_LIMIT:
        return False
    return last_read is None or changed_pixels(current, last_read) > CHANGE_LIMIT


def read_table(table, roles=None):
    cards = {}
    for zone, crops in extract_cards(table).items():
        cards[zone] = []
        for crop in crops:
            cards[zone].extend(detect_cards(crop))

    chips, roles = find_chips(table, roles)
    players = {}
    for player in PLAYERS:
        players[player] = {
            "cards": cards[player],
            "chips": chips[player],
            "bet": sum(chips[player]),
        }
    return {"community_cards": cards["community"], "players": players, "roles": roles}


def analyze_frame(frame, roles=None):
    table = find_table(frame)
    if table_preview(table) is None:
        return None
    return read_table(table, roles)


def read_frames(video):
    previous = None
    last_read = None
    last_result = None
    roles = None
    frame_number = 0

    while True:
        ok, frame = video.read()
        if not ok:
            break

        result = None
        if frame_number % FRAME_STEP == 0:
            table = find_table(frame)
            current = table_preview(table)
            if is_key_frame(current, previous, last_read):
                result = read_table(table, roles)
                if len(set(result["roles"].values())) == 3:
                    roles = result["roles"]

                # Po zmianie odczytu analizujemy jeszcze jedną stabilną klatkę na potwierdzenie.
                last_read = current if result == last_result else None
                last_result = result
            previous = current

        frame_number += 1
        yield frame, result


def print_result(source, result):
    if result is None:
        print(f"{source} | Brak czytelnego stołu")
        return

    board = " ".join(result["community_cards"]) or "-"
    parts = [source, f"Stół: {board}"]
    for number, player_id in enumerate(PLAYERS, 1):
        player = result["players"][player_id]
        role = result["roles"].get(player_id, "?")
        hand = " ".join(player["cards"]) or "-"
        parts.append(f"P{number} ({role}): {player['bet']} [{hand}]")
    print(" | ".join(parts))


def analyze_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise SystemExit(f"Nie udało się otworzyć filmu: {path}")

    last_result = None
    try:
        for i, (_, result) in enumerate(read_frames(video), 1):
            if result and result != last_result:
                print_result(f"Klatka {i}", result)
                last_result = result
    finally:
        video.release()
    if last_result is None:
        print("Nie znaleziono czytelnej klatki.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze_video(sys.argv[1])
    else:
        for name in ("test_table_01", "test_table_02", "test_table_03"):
            frame = cv2.imread(f"images/{name}.jpg")
            print_result(name, analyze_frame(frame))
