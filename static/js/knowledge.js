/** One preview per submitted question. Compare only on request, without changing agent settings. */
import {
  $, api, el, emptyNote, errorText, formatMs, pct, plural, setContent, skeleton,
} from './dom.js';

let pending;

export function clearSearch() {
  pending?.abort();
  pending = null;
  setContent($('kb-search-results'));
}

function passageCard(hit) {
  const location = [hit.source, hit.section, hit.page ? `page ${hit.page}` : ''].filter(Boolean).join(' › ');
  const text = hit.text || hit.snippet;
  const metrics = el('div', { class: 'kb-metrics' },
    el('span', { text: `Similarity ${pct(hit.score, 0)}`, title: 'Cosine similarity to the query' }),
    hit.keyword_coverage != null && el('span', {
      text: `Keyword coverage ${pct(hit.keyword_coverage, 0)}`,
      title: 'Share of the search terms matched, weighted by rarity',
    }));
  return el('article', { class: 'citation' },
    el('div', { class: 'citation-head' },
      el('span', { class: 'citation-n', text: hit.n }),
      el('span', { class: 'citation-where', text: location, title: location })),
    el('p', { class: 'kb-excerpt', text: hit.snippet }),
    metrics,
    text !== hit.snippet && el('details', { class: 'kb-full' },
      el('summary', { text: 'Full passage' }), el('p', { text })));
}

function renderResults(data, label) {
  const citations = data.citations || [];
  const time = data.latency_ms < 1 ? '<1 ms' : formatMs(data.latency_ms);
  return el('section', { class: 'passages', 'aria-label': label },
    el('div', { class: 'kb-result-head' },
      el('h3', { text: label }),
      el('span', { class: 'help', text: `${plural(citations.length, 'passage')} · ${time}` })),
    el('p', { class: 'kb-query', text: data.query, dir: 'auto' }),
    citations.length ? citations.map(passageCard) : emptyNote('No relevant passages found.'));
}

async function search(event) {
  event.preventDefault();
  clearSearch();
  const query = $('kb-search-input').value.trim();
  const results = $('kb-search-results');
  if (!query) {
    setContent(results, emptyNote('Enter a search question.'));
    return;
  }
  pending = new AbortController();
  const { signal } = pending;
  const path = '/kb/search?' + new URLSearchParams({ q: query });
  setContent(results, skeleton(2));
  const result = await api(path, { admin: true, signal });
  if (signal.aborted) return;
  if (!result.ok) {
    setContent(results, emptyNote(errorText(result, 'Search failed.')));
    return;
  }
  const data = result.data;
  const grid = el('div', { class: 'kb-grid' }, renderResults(data, 'Agent search'));
  setContent(results, grid);
  if (data.query === query) return;
  const note = el('div', { class: 'kb-adjustment' },
    el('span', { text: data.repair_applied ? 'Spelling matched to your documents' : 'Spoken letters joined' }));
  results.prepend(note);
  if (!data.repair_applied) return;

  const baseline = el('div', { id: 'kb-baseline', hidden: true });
  grid.append(baseline);
  const toggle = el('button', {
    type: 'button', class: 'btn btn-sm', text: 'Compare without repair',
    'aria-controls': baseline.id, 'aria-expanded': 'false',
  });
  note.append(toggle);
  let loaded = false;
  toggle.addEventListener('click', async () => {
    baseline.hidden = !baseline.hidden;
    toggle.setAttribute('aria-expanded', String(!baseline.hidden));
    toggle.textContent = baseline.hidden ? 'Compare without repair' : 'Hide comparison';
    if (baseline.hidden || loaded) return;
    loaded = true;
    setContent(baseline, skeleton(2));
    const original = await api(path + '&repair=false', { admin: true, signal });
    if (signal.aborted) return;
    loaded = original.ok;
    setContent(baseline, original.ok ? renderResults(original.data, 'Without repair')
      : emptyNote(errorText(original, 'Comparison failed. Close and reopen to retry.')));
  });
}

export function initSearch() {
  $('kb-search-form').addEventListener('submit', search);
  $('kb-search-input').addEventListener('input', clearSearch);
}
