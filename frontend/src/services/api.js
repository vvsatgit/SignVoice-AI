import targets from '../targets.json';
import include from '../include.json';
// Small fetch wrapper for the SignVoice AI backend.

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim();
export const API_BASE = RAW_API_BASE.replace(/\/+$/, '');

export function apiUrl(path) {
  return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

export function wsUrl(path) {
  const explicit = (import.meta.env.VITE_WS_BASE_URL || '').trim().replace(/\/+$/, '');
  if (explicit) return `${explicit}${path}`;
  if (API_BASE) return `${API_BASE.replace(/^http/i, 'ws')}${path}`;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path}`;
}

export class ApiError extends Error {
  constructor(message, status = 0, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

function detailFromData(data, fallback) {
  if (!data) return fallback;
  if (typeof data.detail === 'string') return data.detail;
  if (Array.isArray(data.detail)) {
    return data.detail.map((item) => item.msg || JSON.stringify(item)).join('; ');
  }
  return fallback;
}

async function request(path, { method = 'GET', body, signal } = {}) {
  let response;
  try {
    response = await fetch(apiUrl(path), {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    throw new ApiError(
      'Cannot reach the SignVoice backend. Check that the FastAPI server is running on port 8000.',
      0,
      null,
    );
  }
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }
  if (!response.ok) {
    const fallback = `Request failed (${response.status}).`;
    throw new ApiError(detailFromData(data, fallback), response.status, data);
  }
  return data;
}

function queryString(params = {}) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') search.set(key, String(value));
  });
  const text = search.toString();
  return text ? `?${text}` : '';
}

export const api = {
  // system
  health: () => request('/api/health'),
  modelStatus: () => request('/api/model/status'),
  startTraining: (payload = {}) => request('/api/model/train', { method: 'POST', body: payload }),
  trainingStatus: () => request('/api/training/status'),
  cancelTraining: () => request('/api/training/cancel', { method: 'POST', body: {} }),
  evaluateModel: () => request('/api/model/evaluate', { method: 'POST', body: {} }),

  // sign library
  signs: async (q = '') => {
    const data = await request('/api/signs' + queryString({ q }));
    const known = new Set(data.items.map(i=>i.label));
    for (const [label,category] of Object.entries(targets)) {
      if (!known.has(label) && label.includes(q.toUpperCase())) data.items.push({label, category, name:label, meaning:'Requested concept. No verified training examples.', sample_count:0, status:'no_data',trained:false});
    }
    for(const item of data.items){
      item.category = targets[item.label] || include[item.label] || item.category;
      if(item.sources?.includes('include')){item.source=item.sources.length>1?'INCLUDE + local':'INCLUDE'; item.is_custom=false; if(item.meaning.startsWith('User-defined')) item.meaning='Isolated word from the INCLUDE collection.';}
    }
    return {...data,items:data.items.sort((a,b)=>Number(b.trained)-Number(a.trained)||a.name.localeCompare(b.name)),total:data.items.length,vocabulary_count:data.items.length};
  },
  addSign: (payload) => request('/api/signs', { method: 'POST', body: payload }),

  // dataset
  datasetStats: (collection='all') => request('/api/dataset/stats'+queryString({collection})),
  preview: id=>request('/api/dataset/preview/'+encodeURIComponent(id)),
  datasetSamples: (label = '') => request(`/api/dataset/samples${queryString({ label })}`),
  addSample: (payload) => request('/api/dataset/samples', { method: 'POST', body: payload }),
  deleteSample: (sampleId) =>
    request(`/api/dataset/samples/${encodeURIComponent(sampleId)}`, { method: 'DELETE' }),

  // sentence
  sentence: (tokens, language = 'en') =>
    request('/api/sentence/generate', { method: 'POST', body: { tokens, language } }),

  report: () => request('/api/model/report'),
  // history
  history: ({ q = '', limit = 50, offset = 0 } = {}) =>
    request(`/api/history${queryString({ q, limit, offset })}`),
  addHistory: (payload) => request('/api/history', { method: 'POST', body: payload }),
  updateHistory: (id, payload) => request(`/api/history/${id}`, { method: 'PATCH', body: payload }),
  deleteHistory: (id) => request(`/api/history/${id}`, { method: 'DELETE' }),
  clearHistory: () => request('/api/history', { method: 'DELETE' }),
  historyStats: () => request('/api/history/stats'),
  historyExportUrl: () => apiUrl('/api/history/export.csv'),

  // settings
  settings: () => request('/api/settings'),
  updateSettings: (patch) => request('/api/settings', { method: 'PUT', body: patch }),
};

export default api;
