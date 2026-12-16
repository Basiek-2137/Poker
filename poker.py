import sys
from time import perf_counter, sleep

import cv2

from overlay import draw_overlay
from recognition import read_frames
from table import PLAYERS


def create_state(starting_balance=625):
    players = {}
    for number, player_id in enumerate(PLAYERS, 1):
        players[player_id] = {
            "name": f"Player {number}",
            "balance": starting_balance,
            "bet": 0,
            "uncertain": False,
            "role": None,
            "cards": [],
        }
    return {
        "players": players,
        "pot": 0,
        "community_cards": [],
        "winner": None,
        "winner_details": None,
        "message": None,
    }


def update_board(board, cards, previous_cards):
    stages = {3: "Flop", 4: "Turn", 5: "River"}
    if cards != previous_cards or len(cards) not in stages or len(cards) <= len(board):
        return None
    if "?" in cards or len(set(cards)) != len(cards) or not set(board).issubset(cards):
        return None
    for card in cards:
        if card not in board:
            board.append(card)
    return stages[len(board)]


def update_bet(player, bet, previous_bet):
    if bet != previous_bet:
        if previous_bet != player["bet"]:
            player["uncertain"] = True
        return 0
    difference = bet - player["bet"]
    if difference < 0 or difference > player["balance"]:
        player["uncertain"] = True
        return 0
    player["uncertain"] = False
    player["bet"] = bet
    player["balance"] -= difference
    return difference


def update_state(state, result, previous):
    players = state["players"]
    if len(set(result["roles"].values())) == 3:
        for player_id, role in result["roles"].items():
            players[player_id]["role"] = role
    if previous is None:
        return None

    board = state["community_cards"]
    stage = update_board(board, result["community_cards"], previous["community_cards"])

    seen = set(board)
    for player in players.values():
        seen.update(player["cards"])

    changes = []
    for number, (player_id, player) in enumerate(players.items(), 1):
        current = result["players"][player_id]
        before = previous["players"][player_id]
        difference = update_bet(player, current["bet"], before["bet"])
        if difference:
            changes.append(f"P{number} +{difference}")

        for card in current["cards"]:
            if card != "?" and card in before["cards"] and card not in seen and len(player["cards"]) < 2:
                player["cards"].append(card)
                seen.add(card)

    state["pot"] = sum(player["bet"] for player in players.values())
    if stage:
        return {"text": stage, "kind": "info"}
    if changes:
        return {"text": "  ·  ".join(changes), "kind": "action"}
    return None


def play_hand(video):
    state = create_state()
    previous = None
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    next_frame_at = perf_counter()
    message_until = 0

    for number, (frame, result) in enumerate(read_frames(video)):
        if result is not None:
            message = update_state(state, result, previous)
            previous = result
            if message:
                state["message"] = message
                message_until = number + 2 * fps

        if number >= message_until:
            state["message"] = None
        if frame.shape[0] > frame.shape[1]:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imshow("Poker", draw_overlay(frame, state))
        key = cv2.waitKeyEx(1)
        if key == ord(" "):
            key = cv2.waitKeyEx(0)
            next_frame_at = perf_counter()
        if key == ord("r"):
            return True
        if key in (27, ord("q")):
            break

        next_frame_at += 1 / fps
        remaining = next_frame_at - perf_counter()
        if remaining > 0:
            sleep(remaining)
    return False


def play_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise SystemExit(f"Nie udało się otworzyć filmu: {path}")

    try:
        cv2.namedWindow("Poker", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cv2.resizeWindow("Poker", max(width, height), min(width, height))
        while play_hand(video):
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    play_video(sys.argv[1] if len(sys.argv) > 1 else "samples/poker_demo.mp4")
