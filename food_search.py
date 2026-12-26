"""Offline USDA food search with ranking, typo tolerance, and Russian queries."""

import difflib
import gzip
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

INDEX_PATH = Path(__file__).resolve().parent / "usda_foods.json.gz"

# Words that carry no meaning for matching.
STOP = set("a an and as at by for from in of on or the to with w nfs ns not further specified".split())
# Qualifiers describing the ordinary form of a food: almost free.
PLAIN = set("raw cooked fresh regular plain whole boiled made type variety all prepared home homemade "
            "recipe restaurant commercially ready eat fat added no salt without white commercial "
            "includes usda commodity food distribution program".split())
# Forms people rarely mean unless they ask for them.
UNUSUAL = set("dry dried dehydrated powder mix uncooked unprepared babyfood baby infant toddler human imitation "
              "substitute vegetarian meatless vegan candied dessert flavored flavor dressing cracker "
              "frozen canned condensed concentrate unenriched lowfat nonfat reduced free light diet "
              "dirty malted industrial leftover microwaved kit filling topping bran flour".split())

# Names USDA describes differently, including several Food-101 labels.
ALIASES = {
    "baby back rib": "pork spareribs cooked roasted", "beef carpaccio": "beef tenderloin raw",
    "beef tartare": "beef ground raw", "beet salad": "beets cooked", "beignet": "doughnut raised",
    "breakfast burrito": "burrito egg", "caprese salad": "mozzarella cheese tomato basil",
    "cheese plate": "cheese cheddar", "chicken wing": "chicken wing fried",
    "churro": "churros", "croque madame": "ham cheese sandwich grilled",
    "cup cake": "cupcake", "donut": "doughnut", "edamame": "edamame cooked",
    "escargot": "snail", "filet mignon": "beef tenderloin steak cooked",
    "foie gra": "pate de foie gras", "french onion soup": "onion soup french",
    "fried calamari": "squid fried", "gyoza": "dumpling pot sticker", 
    "huevo ranchero": "huevos rancheros",
    "lobster roll sandwich": "lobster salad", "macaron": "cookie macaroon",
    "omelette": "egg omelet", "omelet": "egg omelet", "panna cotta": "custard",
    "peking duck": "duck cooked skin eaten", "poutine": "potato french fries cheese gravy",
    "prime rib": "beef rib roast cooked", "pulled pork sandwich": "pork barbecue sandwich",
    "sashimi": "tuna raw", "seaweed salad": "seaweed", "spaghetti bolognese": "pasta tomato based sauce meat",
    "spaghetti carbonara": "pasta cream sauce meat", "spring roll": "egg roll beef pork", "takoyaki": "octopus",
    "tuna tartare": "tuna raw", "fish chip": "fish battered fried", "gnocchi": "gnocchi potato",
    "beetroot": "beet", "aubergine": "eggplant", "courgette": "zucchini", "prawn": "shrimp",
    "coke": "cola", "coca cola": "cola", "soda": "soft drink", "oatmeal": "oatmeal cooked",
    "steak": "beef steak", "burger": "hamburger", "cheeseburger": "cheeseburger",
    "yoghurt": "yogurt", "porridge": "oatmeal cooked", "buckwheat": "buckwheat groats cooked",
    "dumpling": "wonton dumpling pot sticker", "pasta": "pasta cooked", "rice": "rice white cooked",
    "chip": "potato chips", "coffee": "coffee brewed", "tea": "tea hot black", "egg": "egg whole boiled",
    "bread": "bread white", "chicken": "chicken breast cooked", "chicken breast": "chicken breast cooked",
    "milk": "milk whole", "cheese": "cheese cheddar", "potato": "potato boiled", "fish": "fish nfs",
    "beef": "beef cooked", "pork": "pork chop", "sausage": "sausage nfs", "juice": "fruit juice",
    "ramen": "ramen noodle soup",
    "borsch": "borscht", "crepe": "crepe plain",
    "caesar salad": "caesar salad romaine", "lasagna": "lasagna with meat", "tomato": "tomato raw",
    "carrot": "carrot raw", "cucumber": "cucumber raw", "onion": "onion raw", "salmon": "salmon baked broiled",
    "milkshake": "milk shake", "chocolate cake": "cake cupcake chocolate icing", "spaghetti": "pasta cooked",
    "lobster bisque": "lobster gumbo", "shrimp grit": "grits cheese", "risotto": "rice white cooked fat added",
    "cannoli": "cream puff eclair custard", "avocado": "avocado raw",
}

# Aliases that point to a similar food because USDA has no entry for the dish.
SIMILAR_ONLY = {
    "beef carpaccio", "beef tartare", "beet salad", "beignet", "cannoli", "cheese plate", "croque madame", "fish chip",
    "lobster bisque", "lobster roll sandwich", "macaron", "panna cotta", "peking duck", "poutine",
    "risotto", "sashimi", "seaweed salad", "shrimp grit", "spaghetti carbonara", "takoyaki", "tuna tartare",
}

# Russian phrases and words. Keys may be any case form close to these.
RUSSIAN = {
    "яблочный пирог": "apple pie", "куриное филе": "chicken breast", "куриная грудка": "chicken breast",
    "картофель фри": "french fries", "картошка фри": "french fries", "жареная картошка": "potato home fries",
    "картофельное пюре": "potato mashed", "пюре": "potato mashed", "цветная капуста": "cauliflower",
    "квашеная капуста": "sauerkraut", "болгарский перец": "pepper sweet red", "сладкий перец": "pepper sweet red",
    "морская капуста": "seaweed", "грецкий орех": "walnuts", "грецкие орехи": "walnuts",
    "сливочное масло": "butter", "подсолнечное масло": "sunflower oil", "растительное масло": "vegetable oil",
    "оливковое масло": "olive oil", "овсяная каша": "oatmeal", "гречневая каша": "buckwheat",
    "манная каша": "cream of wheat cooked", "рисовая каша": "rice", "пшенная каша": "millet cooked",
    "черный хлеб": "bread rye", "ржаной хлеб": "bread rye", "белый хлеб": "bread white",
    "салат цезарь": "caesar salad", "греческий салат": "greek salad", "салат оливье": "potato salad",
    "красная рыба": "salmon", "молочный коктейль": "milk shake", "апельсиновый сок": "orange juice",
    "яблочный сок": "apple juice", "томатный сок": "tomato juice", "томатный соус": "tomato sauce",
    "луковые кольца": "onion rings", "куриный суп": "chicken noodle soup", "грибной суп": "mushroom soup",
    "сгущенное молоко": "condensed milk sweetened", "вареная колбаса": "bologna", "жареный рис": "fried rice",
    "куриные крылышки": "chicken wings", "морковный торт": "carrot cake", "шоколадный торт": "chocolate cake",
    "яичница": "egg whole fried", "вареное яйцо": "egg whole boiled", "зеленый чай": "tea hot green",
    "яблоко": "apple", "банан": "banana", "апельсин": "orange", "мандарин": "tangerine", "груша": "pear",
    "виноград": "grapes", "арбуз": "watermelon", "дыня": "cantaloupe", "клубника": "strawberries",
    "малина": "raspberries", "вишня": "cherries", "черешня": "cherries", "персик": "peach", "абрикос": "apricot",
    "слива": "plum", "лимон": "lemon", "гранат": "pomegranate", "киви": "kiwi", "ананас": "pineapple",
    "манго": "mango", "авокадо": "avocado", "изюм": "raisins", "финики": "dates", "черника": "blueberries",
    "хурма": "persimmon", "помидор": "tomato", "томат": "tomato", "огурец": "cucumber", "картофель": "potato",
    "картошка": "potato", "морковь": "carrots", "морковка": "carrots", "лук": "onion", "чеснок": "garlic",
    "капуста": "cabbage", "свекла": "beets", "баклажан": "eggplant", "кабачок": "zucchini", "тыква": "pumpkin",
    "перец": "pepper sweet red", "кукуруза": "corn", "горох": "peas", "фасоль": "beans", "чечевица": "lentils",
    "нут": "chickpeas", "грибы": "mushrooms", "салат": "lettuce", "шпинат": "spinach", "редис": "radish",
    "курица": "chicken", "индейка": "turkey", "говядина": "beef", "свинина": "pork", "баранина": "lamb",
    "утка": "duck", "печень": "beef liver", "фарш": "ground beef", "стейк": "steak", "котлета": "meat patty",
    "бекон": "bacon", "ветчина": "ham", "колбаса": "salami", "сосиска": "frankfurter", "сарделька": "sausage",
    "шашлык": "shish kabob", "рыба": "fish", "лосось": "salmon", "семга": "salmon", "тунец": "tuna",
    "сельдь": "herring", "селедка": "herring pickled", "скумбрия": "mackerel", "треска": "cod",
    "форель": "trout", "икра": "caviar", "креветки": "shrimp", "кальмар": "squid", "краб": "crab",
    "мидии": "mussels", "устрицы": "oysters", "яйцо": "egg", "яйца": "egg", "омлет": "egg omelet",
    "молоко": "milk", "кефир": "kefir", "йогурт": "yogurt", "творог": "cottage cheese", "сметана": "sour cream",
    "сливки": "cream heavy", "сыр": "cheese", "масло": "butter", "мороженое": "ice cream", "майонез": "mayonnaise",
    "кетчуп": "ketchup", "горчица": "mustard", "мед": "honey", "сахар": "sugar", "варенье": "jam", "джем": "jam",
    "хлеб": "bread", "батон": "bread white", "булочка": "roll white", "лаваш": "pita bread", "лепешка": "flatbread",
    "печенье": "cookie", "торт": "cake", "пирог": "pie", "пирожное": "cupcake", "пончик": "doughnut",
    "блины": "crepe", "блинчики": "crepe", "оладьи": "pancakes", "сырники": "cheese pancakes", "вафли": "waffles",
    "шоколад": "chocolate candy milk", "конфеты": "candy", "зефир": "marshmallow", "чипсы": "potato chips",
    "орехи": "mixed nuts", "миндаль": "almonds", "арахис": "peanuts", "кешью": "cashews", "фисташки": "pistachio nuts",
    "семечки": "sunflower seeds", "рис": "rice", "гречка": "buckwheat", "греча": "buckwheat", "овсянка": "oatmeal",
    "перловка": "barley cooked", "пшено": "millet cooked", "макароны": "pasta", "паста": "pasta",
    "лапша": "noodles cooked", "спагетти": "spaghetti", "каша": "oatmeal", "мюсли": "muesli",
    "борщ": "borscht", "щи": "cabbage soup", "суп": "soup", "солянка": "beef vegetable soup",
    "окрошка": "vegetable soup", "уха": "fish soup", "бульон": "chicken broth", "рассольник": "vegetable soup",
    "пельмени": "dumpling", "вареники": "pierogi", "манты": "dumpling",
    "плов": "rice pilaf", "голубцы": "stuffed cabbage", "самса": "samosa", "самоса": "samosa",
    "шаурма": "gyro sandwich", "шаверма": "gyro sandwich", "лагман": "beef noodle soup", "холодец": "head cheese",
    "винегрет": "beets", "пицца": "pizza", "бургер": "hamburger", "гамбургер": "hamburger",
    "чизбургер": "cheeseburger", "хотдог": "hot dog", "хот дог": "hot dog", "бутерброд": "sandwich",
    "сэндвич": "sandwich", "суши": "sushi", "роллы": "sushi", "рамен": "ramen", "лазанья": "lasagna",
    "равиоли": "ravioli", "ризотто": "risotto", "паэлья": "paella", "хумус": "hummus", "фалафель": "falafel",
    "тирамису": "tiramisu", "чизкейк": "cheesecake", "пахлава": "baklava", "наггетсы": "chicken nuggets",
    "вода": "water tap", "чай": "tea", "кофе": "coffee", "какао": "hot chocolate", "сок": "juice",
    "компот": "fruit juice drink", "квас": "beer", "пиво": "beer", "вино": "wine", "водка": "vodka",
    "лимонад": "lemonade", "кола": "cola", "газировка": "soft drink", "смузи": "smoothie", "коктейль": "milk shake",
}
RUSSIAN_MODIFIERS = {
    "жарен": "fried", "варен": "boiled", "отварн": "boiled", "запечен": "baked", "печен": "baked",
    "тушен": "stewed", "копчен": "smoked", "солен": "salted", "сыр": "raw", "свеж": "raw", "сушен": "dried",
    "гриль": "grilled", "курин": "chicken", "говяж": "beef", "свин": "pork", "рыбн": "fish",
    "овощн": "vegetable", "грибн": "mushroom", "молочн": "milk", "шоколадн": "chocolate", "яблочн": "apple",
    "вишнев": "cherry", "томатн": "tomato", "картофельн": "potato", "сладк": "sweet", "зелен": "green",
    "красн": "red", "бел": "white", "черн": "black", "обезжирен": "nonfat",
}
RUSSIAN_STOP = set("с со и из в на без для по под".split())
RUSSIAN_ENDING = re.compile(
    r"(иями|ями|ами|ого|его|ому|ему|ыми|ими|иях|ах|ях|ов|ев|ей|ой|ий|ый|ая|яя|ое|ее|ые|ие|ом|ем|ам|ям|ую|юю|ою|ых|их|"
    r"а|я|о|е|ы|и|у|ю|ь|й)$")


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "oes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower().replace("_", " "))
    text = "".join(char for char in text if not unicodedata.combining(char)).replace("'", "")
    return [_singular(word) for word in re.findall(r"[a-z]+", text)]


def _russian_stem(word: str) -> str:
    stem = RUSSIAN_ENDING.sub("", word)
    return stem if len(stem) >= 2 else word


def _russian_words(text: str) -> list[str]:
    return re.findall(r"[а-я]+", text.lower().replace("ё", "е"))


_RUSSIAN_BY_STEMS = {
    tuple(_russian_stem(word) for word in _russian_words(phrase)): english
    for phrase, english in RUSSIAN.items()
}
_RUSSIAN_SINGLE = {stems[0]: english for stems, english in _RUSSIAN_BY_STEMS.items() if len(stems) == 1}


def translate(query: str) -> str:
    """Turn a Russian food query into English; other text is returned as is."""
    words = [word for word in _russian_words(query) if word not in RUSSIAN_STOP]
    if not words:
        return query
    stems = [_russian_stem(word) for word in words]
    output: list[str] = []
    position = 0
    while position < len(stems):
        for size in range(min(3, len(stems) - position), 0, -1):
            group = tuple(stems[position:position + size])
            english = _RUSSIAN_BY_STEMS.get(group)
            if english is None and size == 2:  # Russian word order is flexible.
                english = _RUSSIAN_BY_STEMS.get(group[::-1])
            if size == 1 and words[position].endswith(("ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие")):
                english = next((value for key, value in RUSSIAN_MODIFIERS.items()
                                if group[0].startswith(key)), english)
            if english is not None:
                output.append(english)
                position += size
                break
        else:
            stem = stems[position]
            english = next((value for key, value in RUSSIAN_MODIFIERS.items()
                            if len(key) > 3 and stem.startswith(key)), None)
            if english is None:
                close = difflib.get_close_matches(stem, _RUSSIAN_SINGLE, n=1, cutoff=0.75)
                english = _RUSSIAN_SINGLE[close[0]] if close else None
            if english:
                output.append(english)
            position += 1
    latin = " ".join(re.findall(r"[a-zA-Z]+", query))
    return " ".join([*output, latin]).strip()


class FoodIndex:
    def __init__(self, path: Path = INDEX_PATH) -> None:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            self.rows = json.load(source)
        self.tokens: list[frozenset[str]] = []
        self.heads: list[frozenset[str]] = []
        self.base: list[float] = []
        self.postings: dict[str, set[int]] = {}
        for number, (_, name, source_name, *_values) in enumerate(self.rows):
            words = frozenset(tokenize(name))
            self.tokens.append(words)
            self.heads.append(frozenset(tokenize(name.split(",")[0])) - STOP)
            base = 0.0
            if "nfs" in words or "ns as to" in name.lower():
                base += 1.5  # USDA's own "typical" entry for a food.
            if re.search(r"\b[A-Z]{3,}\b|\b[A-Z][a-zA-Z]*'S\b", name.replace("NFS", "").replace("USDA", "")) \
                    or re.search(r"\((?!formerly|includes)[A-Z]", name):
                base -= 2.5  # Restaurant or brand item.
            if source_name.startswith("Survey"):
                base += 0.4
            self.base.append(base)
            for word in words:
                self.postings.setdefault(word, set()).add(number)
        self.vocabulary = [word for word in self.postings if len(word) > 2]

    def _expand(self, word: str) -> dict[str, float]:
        """Index words matching a query word, with a match quality for each."""
        if word in self.postings:
            return {word: 1.0}
        if len(word) >= 3:
            prefixed = [item for item in self.vocabulary if item.startswith(word)]
            if prefixed:
                return {item: 0.85 * len(word) / len(item) + 0.1 for item in prefixed}
        if len(word) >= 4:
            return {item: 0.7 * difflib.SequenceMatcher(None, word, item).ratio()
                    for item in difflib.get_close_matches(word, self.vocabulary, n=3, cutoff=0.78)}
        return {}

    def _rank(self, words: list[str], limit: int) -> tuple[list[int], bool]:
        expansions = [self._expand(word) for word in words]
        known = [expansion for expansion in expansions if expansion]
        # Too many unknown words means any match would be misleading.
        if not known or len(known) * 2 < len(words):
            return [], False
        coverage: dict[int, int] = {}
        for expansion in known:
            for number in set().union(*(self.postings[item] for item in expansion)):
                coverage[number] = coverage.get(number, 0) + 1
        best = max(coverage.values())
        if best * 2 < len(words):
            return [], False
        wanted = {item for expansion in known for item in expansion}
        scored = []
        for number, covered in coverage.items():
            if covered < best:
                continue
            words_here, head = self.tokens[number], self.heads[number]
            score = self.base[number] + sum(
                max((quality for item, quality in expansion.items() if item in words_here), default=0) * 4
                for expansion in known)
            extras = words_here - wanted - STOP
            unusual = len(extras & UNUSUAL)
            plain = len((extras & PLAIN) - UNUSUAL)
            score -= 1.8 * unusual + 0.15 * plain + 0.7 * (len(extras) - unusual - plain)
            if head:
                matched = len(head & wanted) / len(head)
                score += 2.5 * matched if matched < 1 else 3.5
            scored.append((-score, len(self.rows[number][1]), number))
        return [number for *_, number in sorted(scored)[:limit]], best == len(words)

    def _correct(self, word: str) -> str:
        """Fix a misspelled word when it is close to one USDA uses."""
        if word in self.postings or word in ALIASES or len(word) < 4:
            return word
        close = difflib.get_close_matches(word, self.vocabulary, n=1, cutoff=0.8)
        return close[0] if close else word

    def search(self, query: str, limit: int = 10) -> tuple[list[dict[str, Any]], bool]:
        """Return ranked foods and whether they really match the whole query."""
        words = [word for word in dict.fromkeys(tokenize(translate(query))) if word not in STOP]
        key = " ".join(words)
        if key not in ALIASES:
            words = [self._correct(word) for word in words]
            key = " ".join(words)
        numbers, exact = self._rank(words, limit)
        if key in ALIASES:
            alias = [word for word in dict.fromkeys(tokenize(ALIASES[key])) if word not in STOP]
            preferred, _ = self._rank(alias, limit)
            literal = numbers if all(word in self.postings for word in words) and exact else []
            # Keep literal matches after the alias so alternatives stay visible.
            numbers = list(dict.fromkeys(preferred[:limit // 2] + literal + preferred))
            exact = key not in SIMILAR_ONLY
        results, seen = [], set()
        for number in numbers:
            fdc_id, name, source_name, kcal, protein, carbs, fat = self.rows[number]
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            results.append({
                "fdc_id": fdc_id, "description": name, "data_type": source_name,
                "per_100g": {"calories_kcal": kcal, "protein_g": protein,
                             "carbohydrates_g": carbs, "fat_g": fat},
            })
        return results[:limit], exact and bool(results)


@lru_cache(maxsize=1)
def food_index() -> FoodIndex:
    return FoodIndex()
