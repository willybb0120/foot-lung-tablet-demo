// 離線快取：第一次開啟後，模型與程式都存在平板上，之後沒網路也能用
const CACHE = 'foot-lung-v2';
const FILES = ['./', 'index.html', 'style.css', 'app.js', 'manifest.webmanifest', 'sample/foot.jpg',
  'models/unet_foot_fp16.onnx', 'models/lung_student.json', 'vendor/ort.all.min.js',
  'vendor/ort-wasm-simd-threaded.jsep.mjs', 'vendor/ort-wasm-simd-threaded.jsep.wasm',
  'vendor/ort-wasm-simd-threaded.mjs', 'vendor/ort-wasm-simd-threaded.wasm'];
self.addEventListener('install', (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES))));
self.addEventListener('fetch', (e) => e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request))));
