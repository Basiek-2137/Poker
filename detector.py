import cv2
import numpy as np

CARD_WIDTH, CARD_HEIGHT = 200, 280
SYMBOL_SIZE = 32
MIN_CARD_AREA = 900
MIN_FILL = 0.87
MIN_SUIT_SCORE = 0.63
LARGE_SYMBOL_AREA = 4800


def load_templates(folder, names):
    templates = {}
    for name in names:
        path = f"templates/{folder}/{name}.png"
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Brak wzorca: {path}")
        templates[name] = cv2.resize(image, (SYMBOL_SIZE, SYMBOL_SIZE))
    return templates


RANKS = load_templates("ranks", ["J", "Q", "K"])
SUITS = load_templates("suits", ["spades", "hearts", "diamonds", "clubs"])


def match_symbol(symbol, templates):
    symbol = cv2.resize(symbol, (SYMBOL_SIZE, SYMBOL_SIZE))
    best_name, best_score = "?", 0
    for name, template in templates.items():
        score = cv2.matchTemplate(symbol, template, cv2.TM_CCOEFF_NORMED)[0, 0]
        if score > best_score:
            best_name, best_score = name, score
    return best_name, best_score


def find_rectangles(crop, min_brightness):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, min_brightness), (180, 95, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rectangles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CARD_AREA:
            continue

        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        aspect = min(width, height) / max(width, height)
        # Okrągły żeton wypełnia tylko ok. 79% swojego prostokąta.
        if 0.58 <= aspect <= 0.85 and area >= MIN_FILL * width * height:
            rectangles.append(rect)
    return sorted(rectangles, key=lambda rect: rect[0][1])


def warp_card(crop, rect):
    corners = cv2.boxPoints(rect)
    # Lewy górny róg ma najmniejszą sumę współrzędnych x + y.
    top_left = np.argmin(corners.sum(axis=1))
    corners = np.roll(corners, -top_left, axis=0)
    # Pierwszy bok ma być krótszy, żeby karta po wyprostowaniu stała pionowo.
    if np.linalg.norm(corners[1] - corners[0]) > np.linalg.norm(corners[2] - corners[1]):
        corners = corners[[1, 2, 3, 0]]
    right, bottom = CARD_WIDTH - 1, CARD_HEIGHT - 1
    target = np.float32([[0, 0], [right, 0], [right, bottom], [0, bottom]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(crop, matrix, (CARD_WIDTH, CARD_HEIGHT))


def corner_symbols(card):
    # W lewym górnym rogu litera jest nad symbolem koloru.
    corner = cv2.cvtColor(card[:118, :64], cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(corner, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink[:4, :] = 0
    ink[:, :4] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    stats = cv2.connectedComponentsWithStats(ink)[2]
    symbols = []
    for x, y, w, h, area in stats[1:]:
        if area >= 25 and w <= 24 and 9 <= h <= 84:
            symbols.append((x, y, w, h))
    if not symbols:
        return None, None

    x, y, w, h = min(symbols, key=lambda box: box[1])
    rank = ink[y:y+h, x:x+w]
    if h > 45:
        # Gdy oba znaki się stykają, rozdzielamy je w wierszu z najmniejszą ilością tuszu.
        rows = np.count_nonzero(rank, axis=1)
        cut = h // 4 + np.argmin(rows[h // 4:4 * h // 5])
        return rank[:cut], rank[cut:]

    below = [box for box in symbols if box[1] >= y + h and abs(box[0] - x) <= 24]
    if not below:
        return rank, None
    x, y, w, h = min(below, key=lambda box: box[1])
    return rank, ink[y:y+h, x:x+w]


def read_face(card, suit, suit_score):
    rank, rank_score = "?", 0
    for view in (card, cv2.rotate(card, cv2.ROTATE_180)):
        letter, symbol = corner_symbols(view)
        if letter is not None:
            name, score = match_symbol(letter, RANKS)
            if score > rank_score:
                rank, rank_score = name, score
        if symbol is not None:
            name, score = match_symbol(symbol, SUITS)
            if score > suit_score:
                suit, suit_score = name, score

    if rank_score < 0.24 or suit_score < 0.60 or (rank_score + suit_score) / 2 < 0.45:
        return "?"
    return rank + suit[0].upper()


def read_card(card):
    # Na zielonym kanale zarówno czerwony, jak i czarny nadruk jest ciemny.
    green = card[:, :, 1]
    _, ink = cv2.threshold(green, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Odcinamy brzegi i indeksy w rogach, żeby nie policzyć ich jako oczek.
    ink[:10, :] = ink[-10:, :] = 0
    ink[:, :10] = ink[:, -10:] = 0
    ink[:100, :40] = ink[-100:, -40:] = 0

    stats = cv2.connectedComponentsWithStats(ink)[2]
    symbols = []
    for x, y, w, h, area in stats[1:]:
        if area > 290 and w > 12 and h > 15:
            symbols.append((x, y, w, h, area))
    if not symbols:
        return "?"

    # As pik w naszej talii ma duży ozdobny znak na środku.
    x, y, w, h, area = max(symbols, key=lambda s: s[4])
    if area > LARGE_SYMBOL_AREA and w < 150 and h < 155 and y > 40 and len(symbols) <= 4:
        return "AS"

    single = [s for s in symbols if s[2] < 65 and s[3] < 70]
    suit, score = "?", 0
    if single:
        x, y, w, h, _ = max(single, key=lambda s: s[4])
        symbol = ink[y:y+h, x:x+w]
        suit, score = match_symbol(symbol, SUITS)
        other_suit, other_score = match_symbol(cv2.rotate(symbol, cv2.ROTATE_180), SUITS)
        if other_score > score:
            suit, score = other_suit, other_score

    if area < LARGE_SYMBOL_AREA and score >= MIN_SUIT_SCORE:
        count = len(symbols)
        if len(single) != count:
            # Erozja rozdziela stykające się oczka.
            split = cv2.erode(ink, np.ones((11, 11), np.uint8))
            stats = cv2.connectedComponentsWithStats(split)[2]
            count = np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] > 130)
        if 1 <= count <= 10:
            rank = "A" if count == 1 else str(count)
            return rank + suit[0].upper()

    return read_face(card, suit, score)


def detect_cards(crop):
    rectangles = find_rectangles(crop, 155)
    if not rectangles:
        # Wyższy próg czasem oddziela jasną kartę od sąsiedniego obiektu.
        rectangles = find_rectangles(crop, 185)
    return [read_card(warp_card(crop, rect)) for rect in rectangles]
