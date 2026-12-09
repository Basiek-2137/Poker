from pathlib import Path
from time import perf_counter, sleep

import cv2

from overlay import draw_overlay

PLAYER_KEYS = {ord("1"): "player_one", ord("2"): "player_two", ord("3"): "player_three"}
DEMO_HANDS = {
    "player_one": ["9H", "KS"],
    "player_two": ["AD", "5D"],
    "player_three": ["QC", "JS"],
}


def create_state(starting_balance=625):
    return {
        "players": {
            player_id: {"name": f"Player {number}", "balance": starting_balance, "cards": []}
            for number, player_id in enumerate(PLAYER_KEYS.values(), start=1)
        },
        "pot": 0,
        "community_cards": [],
        "winner": None,
        "message": None,
    }


def set_message(state, text, kind="info"):
    state["message"] = {"text": text, "kind": kind} if text else None


def apply_bet(state, player_id, amount):
    player = state["players"][player_id]
    if not 0 < amount <= player["balance"]:
        return False
    player["balance"] -= amount
    state["pot"] += amount
    return True


def cycle_winner(state):
    winners = (None, *state["players"])
    current_index = winners.index(state["winner"])
    state["winner"] = winners[(current_index + 1) % len(winners)]


def reveal_demo_cards(state):
    for player_id, player in state["players"].items():
        if not player["cards"]:
            player["cards"] = DEMO_HANDS[player_id].copy()
            set_message(state, f"{player['name']} odkrywa karty")
            return

    for player in state["players"].values():
        player["cards"] = []
    set_message(state, "Karty graczy zakryte")


def handle_key(key, state):
    if key == ord("q"):
        return False
    if key in PLAYER_KEYS:
        player_id = PLAYER_KEYS[key]
        player_name = state["players"][player_id]["name"]
        if apply_bet(state, player_id, 25):
            set_message(state, f"{player_name} stawia 25", "action")
        else:
            set_message(state, f"{player_name} ma za mało żetonów", "error")
    elif key == ord("w"):
        cycle_winner(state)
    elif key == ord("s"):
        reveal_demo_cards(state)
    elif key == ord("u"):
        set_message(state, "Część kart jest zasłonięta", "warning")
    elif key == ord("e"):
        set_message(state, "Ruch poza kolejnością", "error")
    elif key == ord("c"):
        set_message(state, "")
    return True


def play_demo(sample_path):
    video = cv2.VideoCapture(str(sample_path))
    if not video.isOpened():
        raise RuntimeError(f"Nie udalo sie otworzyc filmu: {sample_path}")
    state = create_state()
    state["community_cards"] = ["AH", "9C", "9D", "5S", "2H"]
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = 1 / fps
    next_frame_at = perf_counter()

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break

            cv2.imshow("Poker", draw_overlay(frame, state))
            if not handle_key(cv2.waitKey(1) & 0xFF, state):
                break

            next_frame_at += frame_interval
            remaining = next_frame_at - perf_counter()
            if remaining > 0:
                sleep(remaining)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sample_path = Path(__file__).parent / "samples" / "poker_demo.mp4"
    play_demo(sample_path)
