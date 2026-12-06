// Print the HTML report to PDF with the locally installed Microsoft Edge.
// Uses playwright-core from %USERPROFILE%\.local\playwright (not a project dependency).
const path = require('path');
const { chromium } = require(path.join(process.env.USERPROFILE, '.local', 'playwright', 'node_modules', 'playwright-core'));

(async () => {
  const src = path.resolve(process.argv[2]);
  const out = path.resolve(process.argv[3]);
  const browser = await chromium.launch({ channel: 'msedge' });
  const page = await browser.newPage();
  await page.goto('file:///' + src.replace(/\\/g, '/'));
  await page.pdf({ path: out, format: 'A4', printBackground: true, preferCSSPageSize: true });
  await browser.close();
  console.log('wrote', out);
})();
