import cv2
import numpy as np

LOWER_GREEN = np.array([35, 40, 30])
UPPER_GREEN = np.array([90, 255, 255])

LOWER_WHITE = np.array([0, 0, 155])
UPPER_WHITE = np.array([180, 70, 255])


class ZoneExtractor:
    """
    Klasa odpowiadajaca za wyciecie z obrazu poszczegolnych miejsc zainteresowania.
    Zwraca Liste o kluczach: community, player_top, playter_right, player_bottom.
    """

    def __init__(self):
        pass

    def get_green_mask(self, image):
        image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(image_hsv, LOWER_GREEN, UPPER_GREEN)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    def findTable(self, image):
        """
        Funkcja znajduje plansze do gry.
        Poprzez progowanie obrazu na podstawie koloru zielonego.
        Zwraca sama plansze.
        """
        clean_mask = self.get_green_mask(image)

        ys, xs = np.where(clean_mask == 255)
        y_min, y_max = np.percentile(ys, [4, 97]).astype(int)
        x_min, x_max = np.percentile(xs, [4, 97]).astype(int)
        table = image[y_min:y_max, x_min:x_max]

        return table

    def extract_cards(self, table):
        """
        Korzystajac z segmentacji obrazu otrzymujemy obiekty ktore pozniej na podstawie wspolrzednych przypisujemy do konkretnego gracza.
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

        cv2.imshow("table", white_mask)

        num_cards, _, card_stats, card_centroids = cv2.connectedComponentsWithStats(white_mask)

        candidates = []
        for i in range(1, num_cards):
            x, y, bw, bh, area = card_stats[i]
            cx, cy = card_centroids[i]

            if area < table_area * 0.007 or bh > h * 0.70 or bw > w * 0.70:
                continue

            candidates.append((x, y, bw, bh, area, cx, cy))

        median_area = np.median([c[4] for c in candidates]) if candidates else 0

        for x, y, bw, bh, area, cx, cy in candidates:
            if median_area > 0 and area > median_area * 1.6:
                n = max(2, int(round(area / median_area)))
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
                crop = table[max(0, py - 5):min(h, py + pbh + 5), max(0, px - 5):min(w, px + pbw + 5)]  # To wycina dana karte

                if cx < w * 0.30 and cy > h * 0.22:
                    result["cards"]["community"].append(crop)
                elif w * 0.28 < cx < w * 0.72 and cy < h * 0.38:
                    result["cards"]["player_one"].append(crop)
                elif cx > w * 0.58 and cy < h * 0.70:
                    result["cards"]["player_two"].append(crop)
                elif cy > h * 0.62 and w * 0.28 < cx < w * 0.72:
                    result["cards"]["player_three"].append(crop)
        return result


zoneE = ZoneExtractor()

if __name__ == '__main__':
    frame = cv2.imread('images/test_table_02.jpg')
    table = zoneE.findTable(frame)
    zones = zoneE.extract_cards(table)
    for zone_name, card_list in zones["cards"].items():
        for idx, card_img in enumerate(card_list):
            cv2.imshow(f"{zone_name}_{idx}", card_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
