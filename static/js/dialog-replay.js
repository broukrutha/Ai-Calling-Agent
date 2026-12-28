/** Replay the stored evaluation, including calendar state observed after each reply. */
import { el, formatDate, formatTime, icon, pill, setContent } from './dom.js';

function calendarView(rows) {
  const content = el('div', { class: 'replay-calendar' },
    el('span', { class: 'replay-label', text: 'Mock calendar' }));
  if (!Array.isArray(rows) || !rows.length) {
    content.append(el('span', { text: Array.isArray(rows) ? 'No booking yet' : 'Calendar snapshot unavailable' }));
  } else {
    for (const row of rows) {
      content.append(el('div', { class: 'replay-appointment' },
        el('span', { text: `${formatDate(row.date)} · ${formatTime(row.slot)}${row.existing ? ' · existing' : ''}` }),
        pill(row.status, row.status === 'confirmed' ? 'good' : 'plain')));
    }
  }
  return content;
}

export function dialogReplay(rows) {
  const scenarios = (rows || []).filter(row => row.transcript?.length);
  if (!scenarios.length) return null;
  const select = el('select', { 'aria-label': 'Booking scenario' }, scenarios.map(row =>
    el('option', { value: row.id, text: `${row.passed ? '' : 'Failed · '}${row.description || row.id}` })));
  select.value = (scenarios.find(row => !row.passed) ||
    scenarios.find(row => row.id === 'book-no-new-time') || scenarios[0]).id;

  let index = 0;
  const progress = el('div', { class: 'replay-progress', 'aria-hidden': 'true' });
  const display = el('div', { 'aria-live': 'polite', 'aria-atomic': 'true' });
  const previous = el('button', { class: 'btn btn-sm', type: 'button', text: 'Previous turn' });
  const next = el('button', { class: 'btn btn-sm btn-primary', type: 'button', text: 'Next turn' });
  const label = el('span', { class: 'replay-step' });

  function render() {
    const turns = scenarios[select.selectedIndex].transcript;
    const turn = turns[index];
    previous.disabled = index === 0;
    next.disabled = index === turns.length - 1;
    label.textContent = `Turn ${index + 1} of ${turns.length}`;
    setContent(progress, turns.map((_, i) => el('span', { class: i <= index ? 'reached' : '' })));
    setContent(display,
      el('div', { class: 'replay-line caller' },
        el('span', { class: 'replay-label', text: 'Caller' }), el('p', { text: turn.user })),
      el('div', { class: 'replay-line' },
        el('span', { class: 'replay-label', text: 'Agent' }), el('p', { text: turn.agent })),
      calendarView(turn.calendar));
  }

  previous.addEventListener('click', () => { index -= 1; render(); });
  next.addEventListener('click', () => { index += 1; render(); });
  select.addEventListener('change', () => { index = 0; render(); });
  render();
  return el('section', { class: 'dialog-replay', 'aria-label': 'Conversation replay' },
    el('div', { class: 'replay-head' }, icon('play'), el('h4', { text: 'Conversation replay' }), label),
    select, progress, display, el('div', { class: 'replay-controls' }, previous, next));
}
