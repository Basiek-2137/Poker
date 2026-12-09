from time import perf_counter, sleep
import cv2
from overlay import draw_overlay

PLAYER_KEYS = {ord("1"): "player_one", ord("2"): "player_two", ord("3"): "player_three"}
LEFT_ARROW_KEYS = (0xF702, 0x250000, 0xFF51)
RIGHT_ARROW_KEYS = (0xF703, 0x270000, 0xFF53)
DEMO_COMMUNITY = ["AH", "9C", "9D", "5S", "2H"]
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
        "winner_details": None,
        "message": None,
    }


def set_message(state, text, kind="info"):
    state["message"] = {"text": text, "kind": kind} if text else None


def apply_bet(state, player_id, amount):
    player = state["players"][player_id]
    if not 0 < amount <= player["balance"]: return False
    player["balance"] -= amount
    state["pot"] += amount
    return True


def create_demo_state():
    state = create_state()
    set_demo_step(state, 0)
    return state


def set_demo_step(state, step):
    step = max(0, min(step, 4))
    if step == state.get("demo_step"): return

    state["demo_step"] = step
    state["community_cards"] = DEMO_COMMUNITY[:3 + min(step, 2)]
    for player_id, cards in DEMO_HANDS.items():
        state["players"][player_id]["cards"] = cards.copy() if step >= 3 else []

    state["winner"] = "player_one" if step == 4 else None
    state["winner_details"] = None
    if step == 4:
        state["winner_details"] = {
            "hand_name": "Trójka dziewiątek",
            "cards": ["9H", "9C", "9D", "AH", "KS"],
        }

    messages = {
        1: "Turn: czwarta karta wspólna",
        2: "River: piąta karta wspólna",
        3: "Gracze odkrywają karty",
    }
    set_message(state, messages.get(step, ""))


def handle_key(key, state):
    if key == ord("q"): return False
    if key in PLAYER_KEYS:
        player_id = PLAYER_KEYS[key]
        player_name = state["players"][player_id]["name"]
        if apply_bet(state, player_id, 25):
            set_message(state, f"{player_name} stawia 25", "action")
        else:
            set_message(state, f"{player_name} ma za mało żetonów", "error")
    elif key in RIGHT_ARROW_KEYS:
        set_demo_step(state, state["demo_step"] + 1)
    elif key in LEFT_ARROW_KEYS:
        set_demo_step(state, state["demo_step"] - 1)
    elif key == ord("r"):
        state.update(create_demo_state())
    elif key == ord("u"):
        set_message(state, "Część kart jest zasłonięta", "warning")
    elif key == ord("e"):
        set_message(state, "Ruch poza kolejnością", "error")
    elif key == ord("c"):
        set_message(state, "")
    return True


def play_demo(sample_path):
    video = cv2.VideoCapture(str(sample_path))
    if not video.isOpened(): raise RuntimeError(f"Nie udało się otworzyć filmu: {sample_path}")

    state = create_demo_state()
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = 1 / fps
    next_frame_at = perf_counter()

    try:
        cv2.namedWindow("Poker", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cv2.resizeWindow("Poker", width, height)

        while True:
            ok, frame = video.read()
            if not ok: break

            cv2.imshow("Poker", draw_overlay(frame, state))
            if not handle_key(cv2.waitKeyEx(1), state): break

            next_frame_at += frame_interval
            remaining = next_frame_at - perf_counter()
            if remaining > 0: sleep(remaining)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    play_demo("samples/poker_demo.mp4")