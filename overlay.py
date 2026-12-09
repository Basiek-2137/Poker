import cv2
import numpy as np


PANEL = (22, 25, 30)
TEXT = (247, 247, 247)
MUTED = (190, 197, 205)
GOLD = (85, 190, 250)
PADDING_X = 16
CARD_WIDTH, CARD_GAP = 30, 6
FONT = cv2.FONT_HERSHEY_SIMPLEX
POLISH_ASCII = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")
CARD_SUITS = str.maketrans("♥♦♣♠", "HDCS")
MESSAGE_STYLES = {
    "info": ("INFO", PANEL, MUTED),
    "action": ("RUCH", (33, 54, 29), (156, 229, 174)),
    "warning": ("! UWAGA", (24, 58, 95), GOLD),
    "error": ("! BLAD", (47, 42, 159), TEXT),
}


def draw_panel(frame, x, y, width, height, color=PANEL, opacity=0.86, radius=12):
    area = frame[y:y + height, x:x + width]
    mask = np.zeros((height, width), dtype=np.uint8)
    left, right = radius, width - radius - 1
    top, bottom = radius, height - radius - 1
    cv2.rectangle(mask, (left, 0), (right, height - 1), 255, -1)
    cv2.rectangle(mask, (0, top), (width - 1, bottom), 255, -1)
    for cx in (left, right):
        for cy in (top, bottom):
            cv2.circle(mask, (cx, cy), radius, 255, -1)

    fill = np.full_like(area, color)
    blended = cv2.addWeighted(area, 1 - opacity, fill, opacity, 0)
    cv2.copyTo(blended, mask, area)


def draw_centered_text(frame, value, center, size, color=TEXT, thickness=1):
    text = str(value)
    text_width = cv2.getTextSize(text, FONT, size, thickness)[0][0]
    x, y = center
    cv2.putText(frame, text, (x - text_width // 2, y), FONT, size, color, thickness, cv2.LINE_AA)


def highlight_winner(frame, winner):
    height, width = frame.shape[:2]
    areas = {
        "player_one": frame[:, :width // 2],
        "player_two": frame[:height // 2, :],
        "player_three": frame[:, width // 2:],
    }
    area = areas.get(winner)
    if area is not None:
        tint = np.full_like(area, GOLD)
        cv2.addWeighted(area, 0.86, tint, 0.14, 0, dst=area)


def draw_cards(frame, cards, x, y, count, hidden=""):
    for i in range(count):
        card = cards[i] if i < len(cards) else None
        card_x = x + i * (CARD_WIDTH + CARD_GAP)
        background = (226, 231, 236) if card else (55, 59, 66)
        draw_panel(frame, card_x, y, CARD_WIDTH, 25, background, opacity=0.95, radius=5)
        label = str(card).translate(CARD_SUITS) if card else hidden
        if label:
            color = MUTED
            if card:
                color = (54, 49, 158) if label.endswith(("H", "D")) else PANEL
            draw_centered_text(frame, label, (card_x + CARD_WIDTH // 2, y + 17), 0.41, color)


def draw_players(frame, players, winner):
    height, width = frame.shape[:2]
    panel_width, panel_height = 172, 56
    side_y = height - 140
    positions = {
        "player_one": (PADDING_X, side_y),
        "player_two": ((width - panel_width) // 2, 12),
        "player_three": (width - panel_width - PADDING_X, side_y),
    }

    for player_id, (x, y) in positions.items():
        player = players[player_id]
        emphasis = GOLD if player_id == winner else TEXT
        draw_panel(frame, x, y, panel_width, panel_height)
        draw_centered_text(frame, player["name"], (x + 50, y + 20), 0.45, MUTED)
        draw_centered_text(frame, player["balance"], (x + 50, y + 44), 0.76, emphasis, 2)
        draw_cards(frame, player["cards"], x + 94, y + 16, 2, hidden="?")


def draw_table_info(frame, pot, cards):
    height, width = frame.shape[:2]
    pot_width, panel_height = 104, 64
    panel_gap = 10
    cards_width = 2 * PADDING_X + 5 * CARD_WIDTH + 4 * CARD_GAP
    x = (width - pot_width - panel_gap - cards_width) // 2
    y = height - panel_height - 14

    draw_panel(frame, x, y, pot_width, panel_height)
    draw_centered_text(frame, "PULA", (x + pot_width // 2, y + 22), 0.43, MUTED)
    draw_centered_text(frame, pot, (x + pot_width // 2, y + 48), 0.82, TEXT, 2)

    x += pot_width + panel_gap
    draw_panel(frame, x, y, cards_width, panel_height)
    draw_centered_text(frame, "KARTY WSPOLNE", (x + cards_width // 2, y + 21), 0.43, MUTED)
    draw_cards(frame, cards, x + PADDING_X, y + 29, 5)


def draw_message(frame, message):
    if not message:
        return
    if isinstance(message, str):
        message = {"text": message, "kind": "info"}
    text = " ".join(message["text"].split()).translate(POLISH_ASCII)
    if not text:
        return

    width = frame.shape[1]
    size = 0.53
    text_width = cv2.getTextSize(text, FONT, size, 1)[0][0]
    max_text_width = width // 3 - 2 * PADDING_X
    if text_width > max_text_width:
        size *= max_text_width / text_width
        text_width = cv2.getTextSize(text, FONT, size, 1)[0][0]

    label, background, accent = MESSAGE_STYLES.get(message["kind"], MESSAGE_STYLES["info"])
    panel_width = max(148, text_width + 2 * PADDING_X)
    x = width - panel_width - PADDING_X
    center_x = x + panel_width // 2
    draw_panel(frame, x, 12, panel_width, 57, background, opacity=0.96)
    draw_centered_text(frame, label, (center_x, 33), 0.48, accent, 2)
    draw_centered_text(frame, text, (center_x, 55), size)


def draw_winner(frame, name):
    height, width = frame.shape[:2]
    panel_width, panel_height = 248, 96
    x = (width - panel_width) // 2
    y = (height - panel_height) // 2
    draw_panel(frame, x, y, panel_width, panel_height, GOLD, opacity=0.95, radius=16)
    draw_panel(frame, x + 2, y + 2, panel_width - 4, panel_height - 4, opacity=0.98, radius=14)
    draw_centered_text(frame, "WYGRYWA", (width // 2, y + 33), 0.53, GOLD, 1)
    draw_centered_text(frame, name, (width // 2, y + 72), 1.10, TEXT, 2)


def draw_overlay(frame, state):
    preview = frame.copy()
    winner = state.get("winner")
    highlight_winner(preview, winner)
    draw_players(preview, state["players"], winner)
    draw_table_info(preview, state["pot"], state["community_cards"])
    draw_panel(preview, PADDING_X, 12, 57, 25, radius=7)
    draw_centered_text(preview, "DEMO", (PADDING_X + 57 // 2, 29), 0.43, MUTED)
    draw_message(preview, state.get("message"))
    if winner in state["players"]:
        draw_winner(preview, state["players"][winner]["name"])
    return preview
