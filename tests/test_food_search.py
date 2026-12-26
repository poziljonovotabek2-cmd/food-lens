"""Search quality tests: the first result must be the everyday form of the food."""

import json
import re
import unittest
from pathlib import Path

from food_search import food_index, translate

CLASSES = json.loads((Path(__file__).resolve().parents[1] / "food101_classes.json").read_text())

TOP_RESULT = {
    # Everyday words that USDA's own ordering gets wrong.
    "rice": r"^Rice, white, cooked", "pizza": r"^Pizza, cheese", "milk": r"^Milk, whole",
    "hot dog": r"^Hot dog, NFS", "french fries": r"^Potato, french fries, NFS", "apple": r"^Apple, raw",
    "egg": r"^Egg, whole, boiled", "tomato": r"^Tomatoes, raw", "coffee": r"^Coffee", "water": r"^Water, NFS",
    "lasagna": r"^Lasagna with meat", "pork": r"^Pork, chop", "chicken breast": r"^Chicken breast",
    "salmon": r"salmon, baked or broiled", "pho": r"^Soup, pho", "milkshake": r"^Milk shake",
    "tomato sauce": r"^Tomato sauce", "orange juice": r"^Orange juice", "peanut butter": r"^Peanut butter",
    "greek yogurt": r"^Yogurt, Greek", "mashed potatoes": r"^Potato, mashed", "baked beans": r"^Baked beans",
    # Typos and partial words.
    "banan": r"^Banana, raw", "brocoli": r"^Broccoli", "chiken soup": r"^Soup, chicken",
    "spagetti": r"^Pasta, cooked", "hamburgr": r"^Hamburger", "PIZZA!!": r"^Pizza, cheese",
    # Russian, in several word forms.
    "борщ": r"borscht", "гречка": r"^Buckwheat groats, roasted, cooked", "рис": r"^Rice, white, cooked",
    "яблоки": r"^Apple, raw", "картошка фри": r"french fries", "сырое яйцо": r"^Egg, whole, raw",
    "сыр": r"^Cheese", "творог": r"^Cheese, cottage", "жареная рыба": r"^Fish.*fried", "огурцы": r"^Cucumber, raw",
    "куриная грудка": r"^Chicken breast", "пельмени": r"dumpling", "плов": r"^Rice pilaf",
    "молоко": r"^Milk, whole", "сметана": r"^Sour cream", "мороженое": r"^Ice cream, NFS",
    "клубника": r"^Strawberries", "тыквенный суп": r"Soup", "запеченная картошка": r"^Potato, baked",
    "индейка": r"^Turkey", "мёд": r"^Honey", "помидор": r"^Tomatoes, raw", "лосось": r"salmon",
}


class SearchTests(unittest.TestCase):
    def test_top_results(self):
        for query, pattern in TOP_RESULT.items():
            with self.subTest(query=query):
                foods, _ = food_index().search(query)
                self.assertTrue(foods, "no results")
                self.assertTrue(re.search(pattern, foods[0]["description"]),
                                [food["description"] for food in foods[:3]])

    def test_every_model_class_has_a_match(self):
        for name in CLASSES:
            with self.subTest(name=name):
                self.assertTrue(food_index().search(name.replace("_", " "))[0])

    def test_marks_substitutes(self):
        self.assertFalse(food_index().search("risotto")[1])
        self.assertFalse(food_index().search("panna cotta")[1])
        self.assertTrue(food_index().search("lasagna")[1])

    def test_unknown_words_give_nothing(self):
        for query in ("asdfgh", "абракадабра", "123", "!!!", ""):
            with self.subTest(query=query):
                self.assertEqual(food_index().search(query)[0], [])

    def test_result_shape(self):
        foods, _ = food_index().search("rice", limit=4)
        self.assertEqual(len(foods), 4)
        self.assertEqual(set(foods[0]["per_100g"]),
                         {"calories_kcal", "protein_g", "carbohydrates_g", "fat_g"})

    def test_english_is_not_translated(self):
        self.assertEqual(translate("apple pie"), "apple pie")


if __name__ == "__main__":
    unittest.main()
