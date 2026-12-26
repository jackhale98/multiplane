// the pictures of the logo that phones and computers show for the installed app, from assets/icon.svg (made by front/logo.py)
import { createRequire } from 'module'; import { readFileSync } from 'fs'; const { chromium } = createRequire('/')('playwright'), at = f => new URL('../assets/' + f, import.meta.url).pathname, svg = readFileSync(at('icon.svg'), 'utf8'), b = await chromium.launch();
for (const [f, size, share] of [['icon-192.png', 192, .72], ['icon-512.png', 512, .72], ['icon-maskable.png', 512, .56]]) {      // share: how much of the square the plates take up. A maskable one can be cut to a circle
  const p = await b.newPage({ viewport: { width: size, height: size }, colorScheme: 'dark' }); await p.setContent(`<style>body{margin:0;height:100vh;display:grid;place-items:center;background:#17191b}svg{width:${share * 100}vw;height:${share * 100}vw}</style>${svg}`); await p.screenshot({ path: at(f) }); await p.close();
}
await b.close();
