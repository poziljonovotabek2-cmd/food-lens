// Browser port of food_search.py. The word lists and foods come from
// search_data.json, which build.py generates from the Python module, and
// tests/test_browser_search.py checks that both give the same results.
(function (root) {
  'use strict';

  function longestMatch(a, b, aLow, aHigh, bLow, bHigh) {
    let bestA = aLow, bestB = bLow, size = 0, lengths = {};
    for (let i = aLow; i < aHigh; i++) {
      const next = {};
      for (let j = bLow; j < bHigh; j++) {
        if (a[i] !== b[j]) continue;
        const length = next[j] = (lengths[j - 1] || 0) + 1;
        if (length > size) { bestA = i - length + 1; bestB = j - length + 1; size = length; }
      }
      lengths = next;
    }
    return [bestA, bestB, size];
  }

  function matchedCount(a, b, aLow, aHigh, bLow, bHigh) {
    if (aLow >= aHigh || bLow >= bHigh) return 0;
    const [i, j, size] = longestMatch(a, b, aLow, aHigh, bLow, bHigh);
    if (!size) return 0;
    return size + matchedCount(a, b, aLow, i, bLow, j) + matchedCount(a, b, i + size, aHigh, j + size, bHigh);
  }

  // Same result as Python's difflib.SequenceMatcher(None, a, b).ratio().
  const ratio = (a, b) => 2 * matchedCount(a, b, 0, a.length, 0, b.length) / (a.length + b.length);

  function sharedLetters(a, b) {
    const counts = {};
    let shared = 0;
    for (const char of b) counts[char] = (counts[char] || 0) + 1;
    for (const char of a) if (counts[char] > 0) { counts[char]--; shared++; }
    return shared;
  }

  // Same result as Python's difflib.get_close_matches.
  function closeMatches(word, options, count, cutoff) {
    const found = [];
    for (const option of options) {
      const total = option.length + word.length;
      if (2 * Math.min(option.length, word.length) / total < cutoff) continue;
      if (2 * sharedLetters(option, word) / total < cutoff) continue;
      const score = ratio(option, word);
      if (score >= cutoff) found.push([score, option]);
    }
    found.sort((x, y) => y[0] - x[0] || (x[1] < y[1] ? 1 : x[1] > y[1] ? -1 : 0));
    return found.slice(0, count).map(item => item[1]);
  }

  function singular(word) {
    if (word.length > 4 && word.endsWith('ies')) return word.slice(0, -3) + 'y';
    if (word.length > 4 && /(ches|shes|sses|xes|oes)$/.test(word)) return word.slice(0, -2);
    if (word.length > 3 && word.endsWith('s') && !/(ss|us|is)$/.test(word)) return word.slice(0, -1);
    return word;
  }

  function tokenize(text) {
    const plain = text.toLowerCase().replaceAll('_', ' ').normalize('NFKD').replace(/\p{M}/gu, '').replaceAll("'", '');
    return (plain.match(/[a-z]+/g) || []).map(singular);
  }

  const russianWords = text => text.toLowerCase().replaceAll('ё', 'е').match(/[а-я]+/g) || [];
  const unique = items => [...new Set(items)];

  class FoodSearch {
    constructor(data) {
      this.rows = data.foods;
      this.stop = new Set(data.stop); this.plain = new Set(data.plain); this.unusual = new Set(data.unusual);
      this.aliases = new Map(Object.entries(data.aliases)); this.similarOnly = new Set(data.similarOnly);
      this.modifiers = Object.entries(data.russianModifiers); this.russianStop = new Set(data.russianStop);
      this.ending = new RegExp(data.russianEnding);
      this.phrases = new Map(); this.singles = new Map();
      for (const [phrase, english] of Object.entries(data.russian)) {
        const stems = russianWords(phrase).map(word => this.stem(word));
        this.phrases.set(stems.join(' '), english);
      }
      for (const [stems, english] of this.phrases) if (!stems.includes(' ')) this.singles.set(stems, english);
      this.tokens = []; this.heads = []; this.postings = new Map();
      this.rows.forEach((row, number) => {
        const words = new Set(tokenize(row[1]));
        this.tokens.push(words);
        this.heads.push(new Set(tokenize(row[1].split(',')[0]).filter(word => !this.stop.has(word))));
        for (const word of words) {
          if (!this.postings.has(word)) this.postings.set(word, new Set());
          this.postings.get(word).add(number);
        }
      });
      this.vocabulary = [...this.postings.keys()].filter(word => word.length > 2);
    }

    stem(word) {
      const stem = word.replace(this.ending, '');
      return stem.length >= 2 ? stem : word;
    }

    translate(query) {
      const words = russianWords(query).filter(word => !this.russianStop.has(word));
      if (!words.length) return query;
      const stems = words.map(word => this.stem(word)), output = [];
      let position = 0;
      while (position < stems.length) {
        let matched = false;
        for (let size = Math.min(3, stems.length - position); size > 0; size--) {
          const group = stems.slice(position, position + size);
          let english = this.phrases.get(group.join(' '));
          if (english === undefined && size === 2) english = this.phrases.get(`${group[1]} ${group[0]}`);
          if (size === 1 && /(ый|ий|ой|ая|яя|ое|ее|ые|ие)$/.test(words[position])) {
            english = (this.modifiers.find(([key]) => group[0].startsWith(key)) || [null, english])[1];
          }
          if (english !== undefined) { output.push(english); position += size; matched = true; break; }
        }
        if (matched) continue;
        const stem = stems[position];
        let english = this.modifiers.find(([key]) => key.length > 3 && stem.startsWith(key))?.[1];
        if (english === undefined) {
          const close = closeMatches(stem, this.singles.keys(), 1, 0.75);
          if (close.length) english = this.singles.get(close[0]);
        }
        if (english) output.push(english);
        position++;
      }
      return [...output, (query.match(/[a-zA-Z]+/g) || []).join(' ')].join(' ').trim();
    }

    expand(word) {
      if (this.postings.has(word)) return new Map([[word, 1]]);
      if (word.length >= 3) {
        const prefixed = this.vocabulary.filter(item => item.startsWith(word));
        if (prefixed.length) return new Map(prefixed.map(item => [item, 0.85 * word.length / item.length + 0.1]));
      }
      if (word.length >= 4) {
        return new Map(closeMatches(word, this.vocabulary, 3, 0.78).map(item => [item, 0.7 * ratio(word, item)]));
      }
      return new Map();
    }

    rank(words, limit) {
      const known = words.map(word => this.expand(word)).filter(expansion => expansion.size);
      if (!known.length || known.length * 2 < words.length) return [[], false];
      const coverage = new Map(), wanted = new Set();
      for (const expansion of known) {
        const numbers = new Set();
        for (const item of expansion.keys()) { wanted.add(item); for (const number of this.postings.get(item)) numbers.add(number); }
        for (const number of numbers) coverage.set(number, (coverage.get(number) || 0) + 1);
      }
      let best = 0;
      for (const covered of coverage.values()) best = Math.max(best, covered);
      if (best * 2 < words.length) return [[], false];
      const scored = [];
      for (const [number, covered] of coverage) {
        if (covered < best) continue;
        const here = this.tokens[number], head = this.heads[number];
        let quality = 0;
        for (const expansion of known) {
          let top = 0;
          for (const [item, value] of expansion) if (here.has(item)) top = Math.max(top, value);
          quality += top * 4;
        }
        let score = this.rows[number][7] + quality, extras = 0, unusual = 0, plain = 0;
        for (const word of here) {
          if (wanted.has(word) || this.stop.has(word)) continue;
          extras++;
          if (this.unusual.has(word)) unusual++; else if (this.plain.has(word)) plain++;
        }
        score -= 1.8 * unusual + 0.15 * plain + 0.7 * (extras - unusual - plain);
        if (head.size) {
          const matched = [...head].filter(word => wanted.has(word)).length / head.size;
          score += matched < 1 ? 2.5 * matched : 3.5;
        }
        scored.push([score, this.rows[number][1].length, number]);
      }
      scored.sort((x, y) => y[0] - x[0] || x[1] - y[1] || x[2] - y[2]);
      return [scored.slice(0, limit).map(item => item[2]), best === words.length];
    }

    correct(word) {
      if (this.postings.has(word) || this.aliases.has(word) || word.length < 4) return word;
      return closeMatches(word, this.vocabulary, 1, 0.8)[0] || word;
    }

    search(query, limit = 10) {
      const meaningful = text => unique(tokenize(text)).filter(word => !this.stop.has(word));
      let words = meaningful(this.translate(query)), key = words.join(' ');
      if (!this.aliases.has(key)) { words = words.map(word => this.correct(word)); key = words.join(' '); }
      let [numbers, exact] = this.rank(words, limit);
      if (this.aliases.has(key)) {
        const [preferred] = this.rank(meaningful(this.aliases.get(key)), limit);
        const literal = exact && words.every(word => this.postings.has(word)) ? numbers : [];
        numbers = unique([...preferred.slice(0, Math.floor(limit / 2)), ...literal, ...preferred]);
        exact = !this.similarOnly.has(key);
      }
      const foods = [], seen = new Set();
      for (const number of numbers) {
        const [id, name, source, kcal, protein, carbs, fat] = this.rows[number];
        if (seen.has(name.toLowerCase())) continue;
        seen.add(name.toLowerCase());
        foods.push({fdc_id: id, description: name, data_type: source,
          per_100g: {calories_kcal: kcal, protein_g: protein, carbohydrates_g: carbs, fat_g: fat}});
      }
      return {foods: foods.slice(0, limit), exact: exact && foods.length > 0};
    }
  }

  root.FoodSearch = FoodSearch;
  if (typeof module !== 'undefined') module.exports = {FoodSearch};
})(typeof window === 'undefined' ? globalThis : window);
