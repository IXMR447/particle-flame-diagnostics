/* Small, text-only Markdown renderer. Model HTML is always escaped. */
(function(root) {
  const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function inline(text) {
    const tokens = [];
    const token = html => `\u0000${tokens.push(html)-1}\u0000`;
    let safe = escape(String(text).replace(/\u0000/g, ''));
    safe = safe.replace(/`([^`\n]+)`/g, (_, code) => token(`<code>${code}</code>`));
    safe = safe.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    return safe.replace(/\u0000(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }
  function render(text) {
    const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
    const output = [];
    let paragraph = [], list = null, code = null;
    const flush = () => { if (paragraph.length) { output.push(`<p>${inline(paragraph.join('\n')).replace(/\n/g, '<br>')}</p>`); paragraph = []; } };
    const closeList = () => { if (list) { output.push(`</${list}>`); list = null; } };
    const cells = line => line.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
    for (let i=0; i<lines.length; i++) {
      const line = lines[i].trim();
      if (/^```/.test(line)) {
        flush(); closeList();
        if (code === null) code = []; else { output.push(`<pre><code>${escape(code.join('\n'))}</code></pre>`); code = null; }
        continue;
      }
      if (code !== null) { code.push(lines[i]); continue; }
      if (!line) { flush(); closeList(); continue; }
      if (/^(?:---+|\*\*\*+)\s*$/.test(line)) { flush(); closeList(); continue; }
      if (line.includes('|') && i+1<lines.length && /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i+1].trim())) {
        flush(); closeList();
        const head = cells(line); i++;
        let table = '<div class="report-table-wrap"><table><thead><tr>' + head.map(c=>`<th scope="col">${inline(c)}</th>`).join('') + '</tr></thead><tbody>';
        while (i+1<lines.length && lines[i+1].trim().includes('|') && lines[i+1].trim()) {
          const row = cells(lines[++i]);
          table += '<tr>' + head.map((_,n)=>`<td>${inline(row[n] || '')}</td>`).join('') + '</tr>';
        }
        output.push(table + '</tbody></table></div>'); continue;
      }
      const heading = line.match(/^(#{1,6})\s+(.+?)\s*#*$/);
      const numbered = line.match(/^(?:\*\*)?([一二三四五六七八九十]+[、．.][^。！？]{1,45}?)(?:\*\*)?[:：]?$/);
      if (heading || numbered) {
        flush(); closeList();
        const level = heading ? Math.max(3, Math.min(6, heading[1].length+1)) : 3;
        output.push(`<h${level}>${inline(heading ? heading[2] : numbered[1])}</h${level}>`); continue;
      }
      const item = line.match(/^([-*+]\s+|\d+[.)、]\s+)(.+)$/);
      if (item) {
        flush(); const tag = /^\d/.test(item[1]) ? 'ol' : 'ul';
        if (list !== tag) { closeList(); list = tag; output.push(`<${tag}>`); }
        output.push(`<li>${inline(item[2])}</li>`); continue;
      }
      closeList(); paragraph.push(line.replace(/^>\s?/, ''));
    }
    if (code !== null) output.push(`<pre><code>${escape(code.join('\n'))}</code></pre>`);
    flush(); closeList();
    return output.join('\n');
  }
  const api = {render, escape};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ReportFormat = api;
})(typeof window !== 'undefined' ? window : globalThis);
