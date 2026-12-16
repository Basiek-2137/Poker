import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL = (30, 25, 22)
TEXT = (247, 247, 247)
MUTED = (205, 197, 190)
GOLD = (250, 190, 85)
RENDER_SCALE = 2
PADDING_X = 16
CARD_WIDTH, CARD_GAP = 34, 6
CARD_SUITS = str.maketrans("HDCS", "♥♦♣♠")
ROLE_LABELS = {"dealer": "D", "small_blind": "SB", "big_blind": "BB"}
MESSAGE_STYLES = {
    "info": ("INFO", PANEL, MUTED),
    "action": ("RUCH", (29, 54, 33), (174, 229, 156)),
    "warning": ("UWAGA", (95, 58, 24), GOLD),
    "error": ("BŁĄD", (159, 42, 47), TEXT),
}


def draw_panel(draw, x, y, width, height, color=PANEL, opacity=0.86, radius=12):
    left = x * RENDER_SCALE
    top = y * RENDER_SCALE
    right = (x + width) * RENDER_SCALE - 1
    bottom = (y + height) * RENDER_SCALE - 1
    # Czwarta wartość RGBA określa krycie. Przy 0.86 przez panel widać 14% tła.
    fill = (*color, round(opacity * 255))
    draw.rounded_rectangle((left, top, right, bottom), radius * RENDER_SCALE, fill)


def get_font(size, bold=False):
    font_path = "fonts/DejaVuSans-Bold.ttf" if bold else "fonts/DejaVuSans.ttf"
    return ImageFont.truetype(font_path, size * RENDER_SCALE)


def draw_centered_text(draw, value, center, size, color=TEXT, bold=False):
    x, y = center
    position = (x * RENDER_SCALE, y * RENDER_SCALE)
    # Przy "ms" współrzędna x wyznacza środek napisu, a y linię, na której stoją litery.
    draw.text(position, str(value), fill=color, font=get_font(size, bold), anchor="ms")


def highlight_winner(draw, frame_size, winner):
    width, height = frame_size
    areas = {
        "player_one": (0, 0, width // 2, height),
        "player_two": (0, 0, width, height // 2),
        "player_three": (width // 2, 0, width - width // 2, height),
    }
    if winner in areas:
        draw_panel(draw, *areas[winner], GOLD, opacity=0.14, radius=0)


def draw_card_label(draw, card, x, y, hidden):
    label = str(card) if card else hidden
    if not label: return

    color = PANEL if card else MUTED
    if card and len(label) >= 2:
        # Zamieniamy tylko ostatnią literę, żeby w karcie 10D zachować obie cyfry.
        suit = label[-1].translate(CARD_SUITS)
        if suit in "♥♦♣♠":
            label = f"{label[:-1]} {suit}"
            if suit in "♥♦": color = (158, 49, 54)
    draw_centered_text(draw, label, (x + CARD_WIDTH // 2, y + 17), 12, color)


def draw_cards(draw, cards, x, y, count, hidden=""):
    # Na flopie znamy trzy karty, ale od razu rysujemy pięć miejsc, żeby układ się nie przesuwał.
    for i in range(count):
        card = cards[i] if i < len(cards) else None
        card_x = x + i * (CARD_WIDTH + CARD_GAP)
        background = (236, 231, 226) if card else (66, 59, 55)
        draw_panel(draw, card_x, y, CARD_WIDTH, 25, background, opacity=0.95, radius=5)
        draw_card_label(draw, card, card_x, y, hidden)


def draw_players(draw, frame_size, players, winner):
    width, height = frame_size
    panel_width, panel_height = 202, 60
    side_y = height - 146
    positions = {
        "player_one": (PADDING_X, side_y),
        "player_two": ((width - panel_width) // 2, 6),
        "player_three": (width - panel_width - PADDING_X, side_y),
    }

    for player_id, (x, y) in positions.items():
        player = players[player_id]
        emphasis = GOLD if player_id == winner else TEXT
        draw_panel(draw, x, y, panel_width, panel_height)
        role = ROLE_LABELS.get(player["role"])
        if role:
            draw_panel(draw, x + 77, y + 7, 26, 17, GOLD, radius=5)
            draw_centered_text(draw, role, (x + 90, y + 19), 10, PANEL, bold=True)
        name_x = x + 42 if role else x + 58
        draw_centered_text(draw, player["name"], (name_x, y + 20), 13, MUTED)
        draw_centered_text(draw, player["balance"], (x + 58, y + 48), 22, emphasis, bold=True)
        draw_cards(draw, player["cards"], x + 115, y + 8, 2, hidden="?")
        amount = f"≈{player['bet']}" if player["uncertain"] else str(player["bet"])
        draw_centered_text(draw, f"W grze {amount}", (x + 152, y + 50), 11, GOLD)


def draw_table_info(draw, frame_size, pot, cards):
    width, height = frame_size
    pot_width, panel_height = 104, 64
    panel_gap = 10
    card_count = 5
    cards_width = 2 * PADDING_X + card_count * CARD_WIDTH + (card_count - 1) * CARD_GAP
    x = (width - pot_width - panel_gap - cards_width) // 2
    y = height - panel_height - 14

    draw_panel(draw, x, y, pot_width, panel_height)
    draw_centered_text(draw, "PULA", (x + pot_width // 2, y + 22), 13, MUTED)
    draw_centered_text(draw, pot, (x + pot_width // 2, y + 48), 24, bold=True)

    x += pot_width + panel_gap
    draw_panel(draw, x, y, cards_width, panel_height)
    draw_centered_text(draw, "KARTY WSPÓLNE", (x + cards_width // 2, y + 21), 13, MUTED)
    draw_cards(draw, cards, x + PADDING_X, y + 29, card_count, hidden="?")


def draw_message(draw, width, message):
    if not message: return
    if isinstance(message, str): message = {"text": message, "kind": "info"}
    text = " ".join(message["text"].split())
    if not text: return

    size = 15
    # Pillow mierzy tekst na powiększonym obrazie, a szerokość panelu liczymy w pikselach klatki.
    text_width = round(get_font(size).getlength(text) / RENDER_SCALE)
    max_text_width = width // 3 - 2 * PADDING_X
    if text_width > max_text_width:
        size = max(1, int(size * max_text_width / text_width))
        text_width = round(get_font(size).getlength(text) / RENDER_SCALE)

    label, background, accent = MESSAGE_STYLES.get(message["kind"], MESSAGE_STYLES["info"])
    panel_width = max(148, text_width + 2 * PADDING_X)
    x = width - panel_width - PADDING_X
    center_x = x + panel_width // 2
    draw_panel(draw, x, 12, panel_width, 57, background, opacity=0.96)
    draw_centered_text(draw, label, (center_x, 33), 14, accent, bold=True)
    draw_centered_text(draw, text, (center_x, 55), size)


def draw_winner(draw, frame_size, name, details=None):
    width, height = frame_size
    panel_width, panel_height = (290, 142) if details else (248, 96)
    x = (width - panel_width) // 2
    y = (height - panel_height) // 2
    draw_panel(draw, x, y, panel_width, panel_height, GOLD, opacity=0.95, radius=16)
    draw_panel(draw, x + 2, y + 2, panel_width - 4, panel_height - 4, opacity=0.98, radius=14)
    draw_centered_text(draw, "WYGRYWA", (width // 2, y + 28), 15, GOLD)
    draw_centered_text(draw, name, (width // 2, y + 64), 32, bold=True)
    if details:
        cards = details["cards"]
        cards_width = len(cards) * CARD_WIDTH + (len(cards) - 1) * CARD_GAP
        draw_centered_text(draw, details["hand_name"], (width // 2, y + 89), 17, GOLD)
        draw_cards(draw, cards, (width - cards_width) // 2, y + 100, len(cards))


def draw_overlay(frame, state):
    height, width = frame.shape[:2]
    frame_size = (width, height)
    # Rysujemy w skali 2×, żeby tekst i zaokrąglenia były gładsze na pełnym ekranie.
    preview_size = (width * RENDER_SCALE, height * RENDER_SCALE)
    preview = cv2.resize(frame, preview_size, interpolation=cv2.INTER_CUBIC)
    # OpenCV używa kolejności BGR, a Pillow RGB. Po narysowaniu nakładki wracamy do BGR.
    image = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image, "RGBA")

    winner = state.get("winner")
    highlight_winner(draw, frame_size, winner)
    draw_players(draw, frame_size, state["players"], winner)
    uncertain = any(player["uncertain"] for player in state["players"].values())
    pot = f"≈{state['pot']}" if uncertain else state["pot"]
    draw_table_info(draw, frame_size, pot, state["community_cards"])
    draw_message(draw, width, state.get("message"))
    if winner in state["players"]:
        draw_winner(draw, frame_size, state["players"][winner]["name"], state.get("winner_details"))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
