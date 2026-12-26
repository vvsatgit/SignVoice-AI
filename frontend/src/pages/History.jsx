import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Clock,
  Download,
  History as HistoryIcon,
  Loader2,
  MessageSquareText,
  RefreshCw,
  Search,
  Square,
  Trash2,
  Volume2,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';
import { useApp } from '../context/AppContext';
import { api } from '../services/api';
import { formatLabel, formatPercent, formatTime, languageName } from '../utils/format';

export default function History() {
  const { settings, speaking, speak, stopSpeaking, ttsSupported, notify } = useApp();
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [language,setLanguage]=useState('');
  const [query, setQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [actionId, setActionId] = useState(null);
  const [clearing, setClearing] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedQuery(query.trim()), 300);
    return () => clearTimeout(timer);
  }, [query]);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const result = await api.history({ q: debouncedQuery, limit: 100, offset: 0 });
      setItems(result.items || []);
      setTotal(result.total || 0);
    } catch (loadError) {
      setError(loadError?.message || 'Conversation history could not be loaded.');
    } finally {
      setLoading(false);
    }
  }, [debouncedQuery]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleReplay = (item) => {
    if (!ttsSupported) {
      setError('Speech synthesis is not supported by this browser.');
      return;
    }
    speak(item.final_sentence, { language: item.language });
  };

  const handleDelete = async (id) => {
    setActionId(`delete-${id}`);
    setError('');
    setNotice('');
    try {
      await api.deleteHistory(id);
      setItems((previous) => previous.filter((item) => item.id !== id));
      setTotal((previous) => Math.max(0, previous - 1));
      setNotice('History record deleted.');
      notify('History record deleted.', 'info');
    } catch (deleteError) {
      setError(deleteError?.message || 'The record could not be deleted.');
    } finally {
      setActionId(null);
    }
  };

  const handleClearAll = async () => {
    if (items.length === 0 && total === 0) return;
    const confirmed = window.confirm(
      'Delete all conversation history? This permanently removes every saved translation from the local database.',
    );
    if (!confirmed) return;
    setClearing(true);
    setError('');
    setNotice('');
    try {
      const result = await api.clearHistory();
      setItems([]);
      setTotal(0);
      setNotice(`Cleared ${result.deleted} history record${result.deleted === 1 ? '' : 's'}.`);
      notify('Conversation history cleared.', 'info');
    } catch (clearError) {
      setError(clearError?.message || 'History could not be cleared.');
    } finally {
      setClearing(false);
    }
  };

  const exportDisabled = total === 0;

  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="Local records"
        title="Conversation History"
        subtitle="Completed translations are stored in a local SQLite database on this computer. Search, replay, export or delete them."
        actions={
          <>
            <button type="button" className="btn btn-secondary" onClick={loadHistory} disabled={loading}>
              {loading ? <Loader2 size={17} className="spin" /> : <RefreshCw size={17} />}
              Refresh
            </button>
            <a
              href={exportDisabled ? undefined : api.historyExportUrl()}
              className={`btn btn-primary ${exportDisabled ? 'disabled' : ''}`}
              aria-disabled={exportDisabled}
              onClick={(event) => {
                if (exportDisabled) event.preventDefault();
              }}
            >
              <Download size={17} /> Export CSV
            </a>
          </>
        }
      />

      {!settings.save_history && (
        <div className="alert alert-warning" role="status">
          <AlertTriangle size={18} />
          <span>
            History saving is disabled in Settings. New sentences will not be stored, but existing records remain
            visible here. <Link to="/settings" className="text-link">Change in Settings</Link>
          </span>
        </div>
      )}

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={18} /> {error}
        </div>
      )}
      {notice && (
        <div className="inline-note" role="status" aria-live="polite">
          {notice}
        </div>
      )}

      <div className="history-toolbar">
        <label className="search-field">
          <Search size={18} />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search sentences, signs or dates..."
            aria-label="Search conversation history"
          />
        </label>
        <div className="history-toolbar-right"><select aria-label="Filter displayed history by language" value={language} onChange={e=>setLanguage(e.target.value)}><option value="">All languages</option><option value="en">English</option><option value="ta">Tamil</option></select>
          <span className="result-count">
            {total} record{total === 1 ? '' : 's'}
            {debouncedQuery ? ` for "${debouncedQuery}"` : ''}
          </span>
          <button
            type="button"
            className="btn btn-danger-soft btn-sm"
            onClick={handleClearAll}
            disabled={clearing || (total === 0 && items.length === 0)}
          >
            {clearing ? <Loader2 size={15} className="spin" /> : <Trash2 size={15} />}
            Clear history
          </button>
        </div>
      </div>

      {loading && items.length === 0 ? (
        <div className="loading-block">
          <Loader2 size={26} className="spin" /> Loading history...
        </div>
      ) : items.length === 0 ? (
        <div className="card empty-state">
          <div className="empty-icon">
            <HistoryIcon size={26} />
          </div>
          <strong>{debouncedQuery ? 'No history records match your search' : 'No saved translations yet'}</strong>
          <p>
            {debouncedQuery
              ? 'Try a shorter search term or clear the search field.'
              : 'Finish a sentence in the Live Translator to save it here with its signs, sentence, language and confidence.'}
          </p>
          {!debouncedQuery && (
            <Link to="/translator" className="btn btn-primary btn-sm">
              <MessageSquareText size={15} /> Open Live Translator
            </Link>
          )}
        </div>
      ) : (
        <div className="history-list">
          {items.filter(i=>!language||i.language===language).map((item) => {
            const edited = item.final_sentence !== item.generated_sentence;
            return (
              <article className="card history-card" key={item.id}>
                <div className="history-card-head">
                  <div className="history-time">
                    <Clock size={15} />
                    <span>{formatTime(item.timestamp)}</span>
                    <span className="meta-sep">·</span>
                    <span className={`badge badge-${item.language === 'ta' ? 'info' : 'neutral'} tiny`}>
                      {languageName(item.language)}
                    </span>
                    <span className="meta-sep">·</span>
                    <span className="history-confidence">{formatPercent(item.confidence)} confidence</span>
                  </div>
                  <div className="history-actions">
                    {item.model_version && <small>Model {item.model_version.slice(0,10)}</small>}
                    <button className="btn btn-secondary btn-sm" onClick={()=>navigator.clipboard.writeText(item.final_sentence)}>Copy</button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleReplay(item)}
                      disabled={!ttsSupported}
                      aria-label={`Replay sentence: ${item.final_sentence}`}
                    >
                      <Volume2 size={15} /> Replay
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm danger-text"
                      onClick={() => handleDelete(item.id)}
                      disabled={actionId === `delete-${item.id}`}
                      aria-label={`Delete history record ${item.id}`}
                    >
                      {actionId === `delete-${item.id}` ? (
                        <Loader2 size={15} className="spin" />
                      ) : (
                        <Trash2 size={15} />
                      )}
                      Delete
                    </button>
                  </div>
                </div>

                <div className="history-token-row" aria-label="Recognized signs">
                  {item.tokens.length > 0 ? (
                    item.tokens.map((token, index) => (
                      <span className="token-pill small" key={`${item.id}-${index}`}>
                        {formatLabel(token)}
                      </span>
                    ))
                  ) : (
                    <span className="muted small">No signs recorded</span>
                  )}
                </div>

                {edited && (
                  <p className="history-generated">
                    <span>Generated:</span> {item.generated_sentence}
                  </p>
                )}
                <p className="history-final">{item.final_sentence}</p>
              </article>
            );
          })}
          {total > items.length && (
            <p className="muted small show-note">
              Showing the newest {items.length} of {total} records. Use search to narrow the list.
            </p>
          )}
        </div>
      )}

      {speaking && (
        <div className="floating-stop">
          <button type="button" className="btn btn-danger-soft btn-sm" onClick={stopSpeaking}>
            <Square size={14} /> Stop speaking
          </button>
        </div>
      )}
    </div>
  );
}
