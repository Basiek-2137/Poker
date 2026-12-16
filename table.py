import cv2
import numpy as np

LOWER_GREEN = np.array([37, 65, 20])
UPPER_GREEN = np.array([98, 255, 255])

LOWER_WHITE = np.array([0, 0, 155])
UPPER_WHITE = np.array([180, 70, 255])


PLAYERS = ("player_one", "player_two", "player_three")


def chip_value(hue, saturation, brightness):
    if (hue <= 13 or hue > 165) and saturation > 90:
        return 10
    if saturation < 40 and brightness >= 135 and hue < 94:
        return 5
    if 20 <= hue < 83 and saturation > 48:
        return 20
    if 94 <= hue < 125 and saturation > 12 and brightness > 87:
        return 50
    if brightness >= 190 and saturation < 85:
        return 5
    return 100


def find_chips(table, roles=None):
    if not roles or len(set(roles.values())) != 3:
        roles = None
    small = cv2.resize(table, (400, 600), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2HSV)
    saturation = int(np.median(hsv[::6, ::6, 1]) * 0.65)
    felt = cv2.inRange(hsv, (45, saturation, 17), (96, 255, 255))

    distance = cv2.distanceTransform(255 - felt, cv2.DIST_L2, 5)
    local_max = cv2.dilate(distance, np.ones((13, 13), np.uint8))
    peaks = (distance == local_max) & (distance > 8) & (distance < 21)
    centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))[3][1:]

    chips = {player: [] for player in PLAYERS}
    markers = {}
    white_markers = set()
    accepted = []
    centers = centers.round().astype(int)
    for x, y in sorted(centers, key=lambda p: distance[p[1], p[0]], reverse=True):
        if not (10 < x < 390 and 12 < y < 588):
            continue
        on_edge = y < 70 or y > 535 or x > 335
        if roles and on_edge:
            continue
        if any((x - a)**2 + (y - b)**2 < 18**2 for a, b in accepted):
            continue
        accepted.append((x, y))
        radius = round(distance[y, x])
        hue, sat, value = np.median(hsv[y-6:y+7, x-6:x+7], axis=(0, 1))

        if on_edge and radius >= 14:
            if y < 70:
                player = PLAYERS[0]
            elif y > 535:
                player = PLAYERS[2]
            else:
                player = PLAYERS[1]
            if 125 <= hue < 174 and sat > 28:
                markers[player] = "small_blind"
            elif 14 <= hue <= 28 and sat > 120:
                markers[player] = "big_blind"
            elif sat < 80 and value > 150:
                white_markers.add(player)

        if not (115 < x < 288 and 95 < y < 452 and radius <= 16):
            continue
        if y < 202:
            player = PLAYERS[0]
        elif y > 357:
            player = PLAYERS[2]
        elif x >= 195:
            player = PLAYERS[1]
        else:
            continue
        chips[player].append(chip_value(hue, sat, value))

    if len(markers) == 2 and set(markers.values()) == {"small_blind", "big_blind"}:
        for player in white_markers - markers.keys():
            markers[player] = "dealer"
    for values in chips.values():
        values.sort()
    return chips, roles or markers


def green_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = LOWER_GREEN.copy()
    if np.median(hsv[::12, ::12, 1]) > 160:
        lower[1] = 100
    return cv2.inRange(hsv, lower, UPPER_GREEN)


def find_table(frame):
    # Strefy graczy są ustalone dla stołu ustawionego pionowo.
    if frame.shape[1] > frame.shape[0]:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    mask = green_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < mask.size * 0.25:
        return None

    # Pomijamy skrajne wiersze i kolumny z małą ilością zielonego sukna.
    mask = mask[y:y+h, x:x+w]
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) > 0.28 * w)
    cols = np.flatnonzero(np.count_nonzero(mask, axis=0) > 0.28 * h)
    if not len(rows) or not len(cols):
        return None

    table = frame[y + rows[0]:y + rows[-1] + 1, x + cols[0]:x + cols[-1] + 1]
    height, width = table.shape[:2]
    if 1.15 < height / width < 1.9:
        return table
    return None


def card_zone(x, y):
    # Położenie środka karty jako część szerokości i wysokości stołu.
    if x < 0.30 and y > 0.22:
        return "community"
    if 0.28 < x < 0.72 and y < 0.42:
        return "player_one"
    if x > 0.58 and y < 0.70:
        return "player_two"
    if y > 0.62 and 0.28 < x < 0.72:
        return "player_three"
    return None


def extract_cards(table):
    height, width = table.shape[:2]
    card_area = height * width * 0.01
    zones = {"community": [], "player_one": [], "player_two": [], "player_three": []}

    hsv = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)

    # Etykieta 0 to tło. Czytamy karty od góry obróconego stołu.
    for i in sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_TOP]):
        x, y, w, h, area = stats[i]
        if area < 0.7 * card_area or h > height * 0.70 or w > width * 0.70:
            continue
        cx, cy = centers[i]
        zone = card_zone(cx / width, cy / height)
        if zone is None:
            continue

        # Stykające się karty dzielimy wzdłuż dłuższego boku. Jedna zajmuje ok. 1% stołu.
        parts = round(area / card_area) if area > 1.6 * card_area else 1
        step = max(w, h) / parts
        for k in range(parts):
            start = round(k * step)
            end = round((k + 1) * step)
            left, right = (x, x + w) if h >= w else (x + start, x + end)
            top, bottom = (y + start, y + end) if h >= w else (y, y + h)
            crop = table[max(0, top - 5):bottom + 5, max(0, left - 5):right + 5]
            zones[zone].append(crop)

    return zones
