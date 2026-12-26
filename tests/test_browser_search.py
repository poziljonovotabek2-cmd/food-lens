"""The JavaScript food search must return the same results as the Python one."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from food_search import ALIASES, RUSSIAN, food_index, translate
from pages.build import search_data
from tests.test_food_search import CLASSES, TOP_RESULT

SCRIPT = """
const {FoodSearch} = require(process.argv[1]);
const {data, queries} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const search = new FoodSearch(data);
console.log(JSON.stringify(queries.map(query => {
  const {foods, exact} = search.search(query);
  return [search.translate(query), foods, exact];
})));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class BrowserSearchTests(unittest.TestCase):
    def test_same_results_as_python(self):
        queries = [name.replace("_", " ") for name in CLASSES] + [*TOP_RESULT, *ALIASES, *RUSSIAN]
        queries += [query[:-1] for query in TOP_RESULT] + [query[0] + query[2:] for query in RUSSIAN]
        queries += ["", "123", "asdfgh", "Crème brûlée", "жареная курица с рисом", "суп pho", "chiken & rice"]
        script = Path(__file__).resolve().parents[1] / "pages/food_search.js"
        result = subprocess.run(["node", "-e", SCRIPT, str(script)], capture_output=True, text=True, check=True,
                                input=json.dumps({"data": search_data(), "queries": queries}))
        for query, actual in zip(queries, json.loads(result.stdout), strict=True):
            with self.subTest(query=query):
                foods, exact = food_index().search(query)
                self.assertEqual(actual, [translate(query), foods, exact])


if __name__ == "__main__":
    unittest.main()
