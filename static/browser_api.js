// Answers the page's API calls inside the browser, so Food Lens can run on
// static hosting. Photos are classified on the device and never uploaded.
(function () {
  'use strict';
  const asset = path => new URL(`static/${path}`, document.baseURI).href;
  const reply = (data, status = 200) => new Response(JSON.stringify(data), {status, headers: {'Content-Type': 'application/json'}});
  const once = load => { let promise; return () => promise ||= load().catch(error => { promise = null; throw error; }); };
  // Phones often drop a connection while switching networks, so try again.
  async function retry(task) {
    for (const delay of [500, 1500, 3000, 5000]) {
      try { return await task(); } catch { await new Promise(resolve => setTimeout(resolve, delay)); }
    }
    try { return await task(); } catch (error) {
      console.error('Food Lens download failed:', error);
      throw new Error(window.foodLensText[document.documentElement.lang === 'ru' ? 'ru' : 'en'].downloadFailed);
    }
  }
  const download = (path, read) => retry(async () => {
    const response = await fetch(asset(path));
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response[read]();
  });

  const searchData = once(() => download('search_data.json', 'json'));
  const foodSearch = once(async () => new FoodSearch(await searchData()));
  const classifier = once(async () => {
    if (!window.ort) await retry(() => new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = asset('ort/ort.wasm.min.js'); script.onload = resolve;
      script.onerror = () => { script.remove(); reject(new Error('Could not load the recognition engine')); };
      document.head.appendChild(script);
    }));
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = asset('ort/');
    const [engine, model] = await Promise.all([
      download('ort/ort-wasm-simd-threaded.wasm', 'arrayBuffer'), download('food101.onnx', 'arrayBuffer'),
    ]);
    ort.env.wasm.wasmBinary = engine;
    return ort.InferenceSession.create(new Uint8Array(model), {executionProviders: ['wasm']});
  });

  // Weights for Pillow's antialiased bilinear resize, limited to the crop.
  function resizeWeights(inputSize, outputSize, start, count) {
    const scale = inputSize / outputSize, support = Math.max(scale, 1), result = [];
    for (let i = start; i < start + count; i++) {
      const center = (i + 0.5) * scale;
      const low = Math.max(0, Math.trunc(center - support + 0.5));
      const high = Math.min(inputSize, Math.trunc(center + support + 0.5));
      const weights = [];
      let total = 0;
      for (let x = low; x < high; x++) {
        const weight = Math.max(0, 1 - Math.abs((x + 0.5 - center) / support));
        weights.push(weight); total += weight;
      }
      result.push([low, weights.map(weight => weight / total)]);
    }
    return result;
  }

  // Must match `preprocess` in main.py: shorter side 256, center crop 224.
  function preprocess({data, width, height}) {
    const crop = 224, shorter = Math.min(width, height);
    const newWidth = width <= height ? 256 : Math.trunc(256 * width / shorter);
    const newHeight = width <= height ? Math.trunc(256 * height / shorter) : 256;
    const roundEven = value => value % 1 === 0.5 ? 2 * Math.round(value / 2) : Math.round(value);
    const columns = resizeWeights(width, newWidth, roundEven((newWidth - crop) / 2), crop);
    const lines = resizeWeights(height, newHeight, roundEven((newHeight - crop) / 2), crop);
    const top = lines[0][0], bottom = lines[crop - 1][0] + lines[crop - 1][1].length;
    const middle = new Uint8ClampedArray((bottom - top) * crop * 3);
    for (let y = top; y < bottom; y++) for (let x = 0; x < crop; x++) {
      const [low, weights] = columns[x];
      let r = 0, g = 0, b = 0, offset = (y * width + low) * 4;
      for (const weight of weights) { r += data[offset] * weight; g += data[offset + 1] * weight; b += data[offset + 2] * weight; offset += 4; }
      const target = ((y - top) * crop + x) * 3;
      middle[target] = r; middle[target + 1] = g; middle[target + 2] = b;
    }
    const mean = [0.485, 0.456, 0.406], deviation = [0.229, 0.224, 0.225];
    const output = new Float32Array(3 * crop * crop);
    for (let y = 0; y < crop; y++) {
      const [low, weights] = lines[y];
      for (let x = 0; x < crop; x++) for (let channel = 0; channel < 3; channel++) {
        let value = 0;
        for (let k = 0; k < weights.length; k++) value += middle[((low - top + k) * crop + x) * 3 + channel] * weights[k];
        output[(channel * crop + y) * crop + x] = (Math.round(value) / 255 - mean[channel]) / deviation[channel];
      }
    }
    return output;
  }

  async function readPixels(file) {
    const bitmap = await createImageBitmap(file, {colorSpaceConversion: 'none'}); // Applies EXIF rotation; ignores color profiles like main.py.
    try {
      const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale)); canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d', {alpha: false, willReadFrequently: true});
      context.fillStyle = '#fff'; context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return context.getImageData(0, 0, canvas.width, canvas.height);
    } finally { bitmap.close(); }
  }

  let queue = Promise.resolve();
  async function predict(file, count) {
    const [session, {classes}, pixels] = await Promise.all([classifier(), searchData(), readPixels(file)]);
    const input = new ort.Tensor('float32', preprocess(pixels), [1, 3, 224, 224]);
    const run = queue.then(() => session.run({image: input})); // One at a time.
    queue = run.catch(() => {});
    const logits = Array.from((await run).logits.data), highest = Math.max(...logits);
    const odds = logits.map(value => Math.exp(value - highest)), total = odds.reduce((sum, value) => sum + value, 0);
    return odds.map((value, index) => ({food: classes[index], confidence: Number((value / total).toFixed(4))}))
      .sort((a, b) => b.confidence - a.confidence).slice(0, count);
  }

  // Same fields and rules as _open_food_facts_product in main.py.
  async function barcode(code) {
    const response = await fetch(`https://world.openfoodfacts.org/api/v2/product/${code}.json?fields=code,product_name,brands,nutriments`);
    if (response.status === 404) return reply({detail: 'Barcode not found'}, 404);
    if (!response.ok) return reply({detail: 'Open Food Facts returned an error'}, 502);
    const data = await response.json();
    if (data.status !== 1) return reply({detail: 'Barcode not found'}, 404);
    const product = data.product || {}, nutrients = product.nutriments || {};
    const values = {
      calories_kcal: nutrients['energy-kcal_100g'] ?? (nutrients.energy_100g == null ? null : nutrients.energy_100g / 4.184),
      protein_g: nutrients.proteins_100g, carbohydrates_g: nutrients.carbohydrates_100g, fat_g: nutrients.fat_100g,
    };
    const per100g = {};
    for (const [key, value] of Object.entries(values)) {
      if (value == null || value === '' || !Number.isFinite(Number(value))) return reply({detail: 'Incomplete nutrition data'}, 422);
      per100g[key] = Math.round(Number(value) * 100) / 100;
    }
    const description = `${(product.brands || '').trim()} ${(product.product_name || 'Packaged food').trim()}`.trim();
    return reply({barcode: code, source: 'Open Food Facts', food: {description, per_100g: per100g}});
  }

  window.foodLensApi = async (path, options = {}) => {
    const url = new URL(path, 'https://local.invalid');
    if (url.pathname === '/predict') return reply({predictions: await predict(options.body.get('file'), Number(url.searchParams.get('top_k')) || 5)});
    if (url.pathname === '/nutrition/search') {
      const query = (url.searchParams.get('query') || '').trim();
      return reply({query, source: 'USDA FoodData Central', ...(await foodSearch()).search(query)});
    }
    if (url.pathname.startsWith('/nutrition/barcode/')) return barcode(url.pathname.split('/').pop());
    if (url.pathname === '/classes') { const {classes} = await searchData(); return reply({count: classes.length, classes}); }
    if (url.pathname === '/feedback') return reply({status: 'saved', id: crypto.randomUUID(), review_status: 'local'});
    return reply({detail: 'Not found'}, 404);
  };

  // Text that differs because nothing is sent to a server.
  window.foodLensText = {
    en: {
      downloadFailed: 'Could not download the recognition files. Check your internet connection and choose the photo again.',
      analyzing: 'Recognizing the food… The first photo also downloads the model (about 30 MB), so it takes longer.',
      photoCompressing: 'Preparing photo…', wrongIntro: 'Type the correct name to look up its nutrition. The correction is saved only in this browser.',
      saved: 'Correction saved in this browser.', sentForReview: 'Saved here', correctionsTitle: 'Your corrections',
      correctionsIntro: 'Corrections are kept only in this browser. They are not sent anywhere and do not train the model.',
      correctionEmpty: 'No corrections in this browser yet.', correctionStorageFailed: 'Could not save the correction in this browser.',
      correctionQueueFailed: 'Food selected, but its correction could not be saved.', apiDocs: 'Source code',
      pwaNote: 'Photos are recognized on your device and never uploaded. After the first photo, recognition and food search also work offline; barcodes need internet.',
    },
    ru: {
      downloadFailed: 'Не удалось загрузить файлы для распознавания. Проверьте интернет и выберите фото ещё раз.',
      analyzing: 'Распознаём блюдо… При первом фото загружается модель (около 30 МБ), поэтому это займёт больше времени.',
      photoCompressing: 'Подготавливаем фото…', wrongIntro: 'Введите правильное название, чтобы найти данные о питании. Исправление хранится только в этом браузере.',
      saved: 'Исправление сохранено в этом браузере.', sentForReview: 'Сохранено здесь', correctionsTitle: 'Ваши исправления',
      correctionsIntro: 'Исправления хранятся только в этом браузере. Они никуда не отправляются и не обучают модель.',
      correctionEmpty: 'В этом браузере пока нет исправлений.', correctionStorageFailed: 'Не удалось сохранить исправление в этом браузере.',
      correctionQueueFailed: 'Блюдо выбрано, но исправление не удалось сохранить.', apiDocs: 'Исходный код',
      pwaNote: 'Фото распознаются на вашем устройстве и никуда не отправляются. После первого фото распознавание и поиск работают и без интернета; для штрихкодов нужен интернет.',
    },
  };
})();
