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


class ZoneExtractor:
    def get_green_mask(self, image):
        image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = LOWER_GREEN.copy()
        if np.median(image_hsv[::12, ::12, 1]) > 160:
            lower[1] = 100
        return cv2.inRange(image_hsv, lower, UPPER_GREEN)

    def findTable(self, image):
        """
        Funkcja znajduje plansze do gry.
        Poprzez progowanie obrazu na podstawie koloru zielonego.
        Zwraca sama plansze.
        """
        if image.shape[1] > image.shape[0]:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        mask = self.get_green_mask(image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if w * h < image.shape[0] * image.shape[1] * 0.25:
            return None
        mask = mask[y:y+h, x:x+w]
        rows = np.flatnonzero(np.count_nonzero(mask, axis=1) > 0.28 * w)
        cols = np.flatnonzero(np.count_nonzero(mask, axis=0) > 0.28 * h)
        if not len(rows) or not len(cols):
            return None

        table = image[y + rows[0]:y + rows[-1] + 1, x + cols[0]:x + cols[-1] + 1]
        height, width = table.shape[:2]
        if not 1.15 * width < height < 1.9 * width:
            return None
        return table

    def extract_cards(self, table):
        """
        Korzystajac z segmentacji obrazu otrzymujemy obiekty ktore pozniej na podstawie wspolrzednych przypisujemy do konkretnego gracza.
        Polaczone karty dzielimy wzdluz dluzszego boku na podstawie ich powierzchni.
        :param table: wycieta plansza gry
        :return zones: zwraca slownik z obrazami kart dla danego gracza.
        """
        h, w, _ = table.shape
        table_area = h * w
        result = {
            "cards": {
                "community": [],
                "player_one": [],
                "player_two": [],
                "player_three": [],
            }
        }

        hsv_table = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)

        white_mask = cv2.inRange(hsv_table, LOWER_WHITE, UPPER_WHITE)

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(white_mask, contours, -1, 255, thickness=cv2.FILLED)

        num_cards, _, card_stats, card_centroids = cv2.connectedComponentsWithStats(white_mask)

        candidates = []
        for i in range(1, num_cards):
            x, y, bw, bh, area = card_stats[i]
            cx, cy = card_centroids[i]

            if area < table_area * 0.007 or bh > h * 0.70 or bw > w * 0.70:
                continue

            candidates.append((x, y, bw, bh, area, cx, cy))

        card_area = table_area * 0.01

        for x, y, bw, bh, area, cx, cy in sorted(candidates, key=lambda item: item[1]):
            if area > card_area * 1.6:
                n = round(area / card_area)
                parts = []
                if bh >= bw:
                    step = bh / n
                    for k in range(n):
                        py = int(round(y + k * step))
                        ph = int(round(y + (k + 1) * step)) - py
                        parts.append((x, py, bw, ph))
                else:
                    step = bw / n
                    for k in range(n):
                        px = int(round(x + k * step))
                        pw = int(round(x + (k + 1) * step)) - px
                        parts.append((px, y, pw, bh))
            else:
                parts = [(x, y, bw, bh)]

            for px, py, pbw, pbh in parts:
                crop = table[
                    max(0, py - 5):min(h, py + pbh + 5), max(0, px - 5):min(w, px + pbw + 5)]  # To wycina dana karte

                if cx < w * 0.30 and cy > h * 0.22:
                    result["cards"]["community"].append(crop)
                elif w * 0.28 < cx < w * 0.72 and cy < h * 0.42:
                    result["cards"]["player_one"].append(crop)
                elif cx > w * 0.58 and cy < h * 0.70:
                    result["cards"]["player_two"].append(crop)
                elif cy > h * 0.62 and w * 0.28 < cx < w * 0.72:
                    result["cards"]["player_three"].append(crop)
        return result

    def extract_tokens(self, table):
        """
        Wycina zetony ze stolu i przypisuje kazdy zeton do gracza na podstawie
        wspolrzednych, tak samo jak karty.
        :param table: wycieta plansza gry
        :return: slownik {"tokens": {gracz: [crop, ...]}} (tak samo jak karty)
        """
        h, w, _ = table.shape
        result = {
            "tokens": {
                "player_one": [],
                "player_two": [],
                "player_three": [],
            }
        }

        hsv_table = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv_table, LOWER_WHITE, UPPER_WHITE)
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(white_mask, contours, -1, 255, thickness=cv2.FILLED)
        num_cards, _, card_stats, _ = cv2.connectedComponentsWithStats(white_mask)

        gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 9)
        card_area_mask = np.zeros((h, w), np.uint8)
        for i in range(1, num_cards):
            x, y, bw, bh, area = card_stats[i]
            if area < (h * w) * 0.007 or bh > h * 0.70 or bw > w * 0.70:
                continue
            y0, y1 = max(0, y - 5), min(h, y + bh + 5)
            x0, x1 = max(0, x - 5), min(w, x + bw + 5)
            gray[y0:y1, x0:x1] = 0
            card_area_mask[y0:y1, x0:x1] = 1

        min_dist = int(w * 0.035)
        found = []

        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=min_dist, param1=110, param2=20,
                                   minRadius=int(w * 0.028), maxRadius=int(w * 0.050))
        if circles is not None:
            for cx, cy, r in circles[0]:
                cx, cy, r = int(cx), int(cy), int(r)
                if 0 <= cy < h and 0 <= cx < w and not card_area_mask[cy, cx]:
                    found.append((cx, cy, r))

        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=min_dist, param1=110, param2=9,
                                   minRadius=int(w * 0.028), maxRadius=int(w * 0.042))
        if circles is not None:
            for cx, cy, r in circles[0]:
                cx, cy, r = int(cx), int(cy), int(r)
                if not (0 <= cy < h and 0 <= cx < w) or card_area_mask[cy, cx]:
                    continue
                if all((cx - fx) ** 2 + (cy - fy) ** 2 >= (0.75 * (r + fr)) ** 2 for fx, fy, fr in found):
                    found.append((cx, cy, r))


        players = {
            "player_one": (int(w * 0.45), int(h * 0.18)),
            "player_two": (int(w * 0.80), int(h * 0.42)),
            "player_three": (int(w * 0.55), int(h * 0.82)),
        }

        for cx, cy, r in found:
            if cx < w * 0.15 or cx > w * 0.88 or cy < h * 0.12 or cy > h * 0.90:
                continue

            owner = None
            best_distance = None
            for player, (px, py) in players.items():
                distance = (cx - px) ** 2 + (cy - py) ** 2
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    owner = player

            crop = table[max(0, cy - r - 4):min(h, cy + r + 4),
                         max(0, cx - r - 4):min(w, cx + r + 4)]
            result["tokens"][owner].append(crop)

        return result


if __name__ == '__main__':
    extractor = ZoneExtractor()
    frame = cv2.imread('images/test_table_01.jpg')
    table = extractor.findTable(frame)
    tokens = extractor.extract_tokens(table)["tokens"]
    for player, crops in tokens.items():
        print(f"{player} | liczba wycinków (Hough): {len(crops)}")
