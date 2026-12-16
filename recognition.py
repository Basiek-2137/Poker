import sys

import cv2
import numpy as np

from detector import CardDetector
from table import PLAYERS, ZoneExtractor, find_chips

extractor = ZoneExtractor()
detector = CardDetector()


def table_preview(table):
    if table is None:
        return None

    small = cv2.resize(table, (200, 300), interpolation=cv2.INTER_AREA)
    small[:35] = small[265:] = small[:, 168:] = small[:78, :50] = 0

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, (0, 44, 75), (22, 160, 215))
    hand = cv2.erode(skin, np.ones((12, 12), np.uint8))
    if cv2.countNonZero(hand) > 0:
        return None
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def is_key_frame(current, previous, last_read):
    if current is None or previous is None:
        return False
    if np.count_nonzero(cv2.absdiff(current, previous) > 25) > 180:
        return False
    return last_read is None or np.count_nonzero(cv2.absdiff(current, last_read) > 25) > 60


def read_table(table, roles):
    zones = extractor.extract_cards(table)["cards"]
    cards = detector.detect_zones(zones)
    chips, roles = find_chips(table, roles)

    def labels(zone):
        return [card.rank + card.suit[0].upper() if card.known else "?" for card in cards[zone]]

    players = {}
    for player in PLAYERS:
        players[player] = {
            "cards": labels(player),
            "chips": chips[player],
            "bet": sum(chips[player]),
        }
    return {"community_cards": labels("community"), "players": players, "roles": roles}


def analyze_frame(frame, roles=None):
    table = extractor.findTable(frame)
    if table_preview(table) is None:
        return None
    return read_table(table, roles)


def read_frames(video):
    previous = last_read = last_result = roles = None
    frame_number = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break

        result = None
        if frame_number % 3 == 0:
            table = extractor.findTable(frame)
            current = table_preview(table)
            if is_key_frame(current, previous, last_read):
                result = read_table(table, roles)
                if len(set(result["roles"].values())) == 3:
                    roles = result["roles"]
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
