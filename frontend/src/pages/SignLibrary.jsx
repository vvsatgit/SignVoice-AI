import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  Hand,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import Modal from '../components/Modal';
import PracticeModal from '../components/PracticeModal';
import { useApp } from '../context/AppContext';
import { api } from '../services/api';

const STATUS_FILTERS = [
  { value: 'all', label: 'All signs' },
  { value: 'ready', label: 'Trained' },
  { value: 'samples', label: 'Samples available' },
  { value: 'needs_training', label: 'Untrained samples' },
  { value: 'no_data', label: 'No samples' },
];

const EMPTY_FORM = { name: '', meaning: '', category: '', reference_media: '' };

export default function SignLibrary() {
  const { notify, modelStatus, settings } = useApp();
  const [library, setLibrary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [category,setCategory] = useState('');
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [addOpen, setAddOpen] = useState(false);
  const [form, setForm] = useState(EMPTY_FORM);
  const [formError, setFormError] = useState('');
  const [saving, setSaving] = useState(false);
  const [practiceSign, setPracticeSign] = useState(null);

  const loadLibrary = useCallback(async () => {
    setError('');
    try {
      const data = await api.signs();
      setLibrary(data);
    } catch (loadError) {
      setError(loadError?.message || 'The sign library could not be loaded.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLibrary();
  }, [loadLibrary, modelStatus?.trained_at]);

  const closeAddModal = useCallback(() => {
    if (saving) return;
    setAddOpen(false);
    setFormError('');
  }, [saving]);

  const closePractice = useCallback(() => setPracticeSign(null), []);

  const items = library?.items || [];
  const counts = useMemo(() => {
    return {
      all: items.length,
      samples: items.filter(item=>item.sample_count>0).length,
      ready: items.filter((item) => item.status === 'ready').length,
      needs_training: items.filter((item) => item.status === 'needs_training').length,
      no_data: items.filter((item) => item.status === 'no_data').length,
    };
  }, [items]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return items.filter((item) => {
      if(category && item.category!==category) return false;
      if (statusFilter === 'samples' ? !item.sample_count : statusFilter !== 'all' && item.status !== statusFilter) return false;
      if (!needle) return true;
      return (
        item.name.toLowerCase().includes(needle) ||
        item.label.toLowerCase().includes(needle) ||
        item.meaning.toLowerCase().includes(needle) ||
        item.category.toLowerCase().includes(needle)
      );
    });
  }, [items, query, statusFilter, category]);

  const openAddModal = () => {
    setForm(EMPTY_FORM);
    setFormError('');
    setAddOpen(true);
  };

  const handleSubmitCustomSign = async (event) => {
    event.preventDefault();
    setFormError('');
    if (!form.name.trim()) {
      setFormError('Enter a sign name.');
      return;
    }
    if (form.meaning.trim().length < 2) {
      setFormError('Enter a short meaning for the sign.');
      return;
    }
    setSaving(true);
    try {
      const response = await api.addSign({
        name: form.name.trim(),
        meaning: form.meaning.trim(),
        category: form.category.trim() || undefined,
        reference_media: form.reference_media.trim() || undefined,
      });
      notify(response.message || 'Custom sign added.', 'success');
      setSaving(false);
      setAddOpen(false);
      setForm(EMPTY_FORM);
      await loadLibrary();
    } catch (submitError) {
      setSaving(false);
      setFormError(submitError?.message || 'The custom sign could not be added.');
    }
  };

  const totalSamples = items.reduce((sum, item) => sum + (item.sample_count || 0), 0);
  const trainedCount = library?.trained_count ?? 0;
  const vocabularyCount = library?.vocabulary_count ?? items.length;

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Vocabulary"
        title="Sign Library"
        subtitle="Search trained signs, recordings and requested concepts. Only trained labels can be recognized."
        actions={
          <>
            <button type="button" className="btn btn-secondary" onClick={loadLibrary} disabled={loading}>
              {loading ? <Loader2 size={17} className="spin" /> : <RefreshCw size={17} />}
              Refresh
            </button>
            <button type="button" className="btn btn-primary" onClick={openAddModal}>
              <Plus size={18} /> Add Custom Sign
            </button>
          </>
        }
      />

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} /> {error}
        </div>
      )}

      <div className="library-summary">
        <div className="library-summary-item">
          <BookOpen size={18} />
          <div>
            <strong>{vocabularyCount}</strong>
            <span>signs in library</span>
          </div>
        </div>
        <div className="library-summary-item">
          <CheckCircle2 size={18} />
          <div>
            <strong>{trainedCount}</strong>
            <span>recognized by current model</span>
          </div>
        </div>
        <div className="library-summary-item">
          <Layers size={18} />
          <div>
            <strong>{totalSamples}</strong>
            <span>collected landmark samples</span>
          </div>
        </div>
        <div className="library-summary-note">
          <Sparkles size={16} />
          <span>
            {modelStatus?.trained
              ? 'Practice mode compares live model predictions with the selected sign.'
              : 'No trained model yet. Cards show which signs still need samples and training.'}
          </span>
        </div>
      </div>

      <div className="library-toolbar">
        <select aria-label="Category" value={category} onChange={e=>setCategory(e.target.value)}><option value="">All categories</option>{[...new Set(items.map(i=>i.category))].sort().map(c=><option key={c}>{c}</option>)}</select>
        <label className="search-field">
          <Search size={18} />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search signs, meanings or categories..."
            aria-label="Search sign library"
          />
        </label>
        <div className="filter-chips" role="group" aria-label="Filter signs by training status">
          {STATUS_FILTERS.map((filter) => (
            <button
              key={filter.value}
              type="button"
              className={`filter-chip ${statusFilter === filter.value ? 'active' : ''}`}
              aria-pressed={statusFilter === filter.value}
              onClick={() => setStatusFilter(filter.value)}
            >
              {filter.label}
              <span className="filter-count">{counts[filter.value]}</span>
            </button>
          ))}
        </div>
      </div>

      {loading && !library ? (
        <div className="loading-block">
          <Loader2 size={26} className="spin" /> Loading sign library...
        </div>
      ) : filtered.length === 0 ? (
        <div className="card empty-state">
          <div className="empty-icon">
            <Search size={26} />
          </div>
          <strong>No signs match your search</strong>
          <p>Try a different word or clear the status filter. You can also add your own custom sign.</p>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setQuery(''); setCategory('');
              setStatusFilter('all');
            }}
          >
            Clear filters
          </button>
        </div>
      ) : (
        <div className="library-grid">
          {filtered.map((item) => {
            const statusInfo =
              item.status === 'ready'
                ? { tone: 'good', label: 'Trained' }
                : item.status === 'needs_training'
                  ? { tone: 'info', label: 'Samples available' }
                  : { tone: 'neutral', label: item.category==='Alphabet'?'Unavailable':'Needs samples' };
            return (
              <article className="card sign-card" key={item.label}>
                <div className="sign-card-head">
                  <div className={`sign-avatar ${item.is_custom ? 'custom' : ''}`} aria-hidden="true">
                    {item.name.slice(0, 1).toUpperCase()}
                  </div>
                  <div className="sign-title">
                    <h3>{item.name}</h3>
                    <span className="sign-code">{item.label}</span>
                  </div>
                  <span className={`badge badge-${statusInfo.tone}`}>{statusInfo.label}</span>
                </div>

                <small>{item.source || (item.sample_count ? 'Local recording' : 'No dataset')}</small><p className="sign-meaning">{item.meaning}</p>

                <div className="sign-tags">
                  <span className="sign-tag">{item.category}</span>
                  {item.is_custom && <span className="sign-tag custom">Custom</span>}
                </div>

                <div className="sign-meta">
                  <span>
                    <Layers size={15} /> {item.sample_count} sample{item.sample_count === 1 ? '' : 's'}
                  </span>
                  <span>
                    <Hand size={15} /> {item.recognition_supported ? 'Recognition on' : 'Recognition off'}
                  </span>
                </div>

                <div className="sign-reference">
                  {item.reference_media ? (
                    <a href={item.reference_media} target="_blank" rel="noopener noreferrer" className="text-link">
                      Reference media <ExternalLink size={13} />
                    </a>
                  ) : (
                    <span className="muted small">No reference media included</span>
                  )}
                </div>

                <div className="sign-card-foot">
                  {item.status === 'no_data' ? (
                    <Link to="/training" className="text-link small">
                      Collect samples
                    </Link>
                  ) : item.status === 'needs_training' ? (
                    <Link to="/" className="text-link small">
                      Train on Dashboard
                    </Link>
                  ) : (
                    <span className="muted small">Ready for live translation</span>
                  )}
                  <button
                    type="button"
                    className={`btn btn-sm ${item.trained ? 'btn-primary' : 'btn-secondary'}`}
                    onClick={() => setPracticeSign(item)}
                  >
                    <Play size={14} /> Practice
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}

      <Modal open={addOpen} title="Add a custom sign" subtitle="Create your own sign entry. It becomes recognizable after you collect samples and train the model." onClose={closeAddModal}>
        <form className="form-stack" onSubmit={handleSubmitCustomSign}>
          {formError && (
            <div className="alert alert-error" role="alert">
              <AlertTriangle size={18} /> {formError}
            </div>
          )}
          <label className="field">
            <span>Sign name *</span>
            <input
              type="text"
              value={form.name}
              onChange={(event) => setForm((previous) => ({ ...previous, name: event.target.value }))}
              placeholder="e.g. Good morning"
              maxLength={30}
              required
              autoFocus
            />
            <small className="field-help">Letters, digits and spaces. It is stored in uppercase, e.g. GOOD MORNING.</small>
          </label>
          <label className="field">
            <span>Meaning *</span>
            <textarea
              value={form.meaning}
              onChange={(event) => setForm((previous) => ({ ...previous, meaning: event.target.value }))}
              placeholder="What does this sign mean?"
              rows={3}
              maxLength={300}
              required
            />
          </label>
          <div className="form-row">
            <label className="field">
              <span>Category</span>
              <input
                type="text"
                value={form.category}
                onChange={(event) => setForm((previous) => ({ ...previous, category: event.target.value }))}
                placeholder="Custom"
                maxLength={40}
              />
            </label>
            <label className="field">
              <span>Reference media link (optional)</span>
              <input
                type="text"
                value={form.reference_media}
                onChange={(event) => setForm((previous) => ({ ...previous, reference_media: event.target.value }))}
                placeholder="https://... (only licensed or your own media)"
                maxLength={500}
              />
            </label>
          </div>
          <div className="inline-warning">
            <AlertTriangle size={15} />
            <span>
              Only add reference media that you own or that is properly licensed. No reference media is bundled with
              this project.
            </span>
          </div>
          <div className="form-actions">
            <button type="button" className="btn btn-secondary" onClick={closeAddModal} disabled={saving}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving ? <Loader2 size={17} className="spin" /> : <Plus size={17} />}
              {saving ? 'Adding...' : 'Add sign'}
            </button>
          </div>
        </form>
      </Modal>

      {practiceSign && <PracticeModal sign={practiceSign} onClose={closePractice} />}
    </div>
  );
}
