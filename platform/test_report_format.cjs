const test = require('node:test');
const assert = require('node:assert/strict');
const format = require('./web/report-format.js');

test('model HTML and metadata-like strings remain plain text', () => {
  const html = format.render('## 结论\n<script>alert(1)</script>\n**<img src=x onerror=alert(1)>**');
  assert.ok(!html.includes('<script>'));
  assert.ok(!html.includes('<img'));
  assert.match(html, /&lt;script&gt;/);
  assert.match(html, /<strong>&lt;img/);
});
test('headings, evidence lists, IDs and comparison tables become report structure', () => {
  const html = format.render('## 一、分析结论\n**待核验**，对象 `P12`。\n\n1. 回看前帧\n2. 排除换号\n\n| 对象 | 帧 |\n| --- | --- |\n| P12 | 000017 |');
  assert.match(html, /<h3>一、分析结论<\/h3>/);
  assert.match(html, /<code>P12<\/code>/);
  assert.match(html, /<ol>\n<li>回看前帧<\/li>/);
  assert.match(html, /<th scope="col">对象<\/th>/);
  assert.match(html, /<td>000017<\/td>/);
});
test('legacy plain reports, fenced text and truncated output keep their content', () => {
  const html = format.render('一、候选摘要\n无确认结论。\n\n```\n<img onerror=x>\n末段');
  assert.match(html, /<h3>一、候选摘要<\/h3>/);
  assert.match(html, /无确认结论/);
  assert.match(html, /&lt;img onerror=x&gt;/);
  assert.match(html, /末段/);
});
