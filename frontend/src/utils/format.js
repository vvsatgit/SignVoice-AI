export function formatLabel(label) {
  if (!label) return '';
  const value = String(label);
  if (value === 'I') return 'I';
  return value
    .toLowerCase()
    .replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

export function languageName(code) {
  return code === 'ta' ? 'Tamil' : 'English';
}

export function formatPercent(value, digits = 0) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  return `${(number * 100).toFixed(digits)}%`;
}

export function formatTime(iso) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleString(undefined, {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function formatClock(iso) {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function confidenceTone(confidence) {
  if (confidence >= 0.8) return 'good';
  if (confidence >= 0.6) return 'medium';
  return 'low';
}

export function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
