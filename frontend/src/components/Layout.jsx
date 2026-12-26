import Spotlight from './Spotlight';
import { AudioLines, ChartColumn } from 'lucide-react';
import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  History,
  Info,
  LayoutDashboard,
  Menu,
  Settings,
  ShieldCheck,
  Sparkles,
  Video,
  Wifi,
  WifiOff,
  X,
  Hand,
} from 'lucide-react';
import { useApp } from '../context/AppContext';

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/translator', label: 'Live Translator', icon: Video },
  { to: '/training', label: 'Sign Training', icon: Hand },
  { to: '/library', label: 'Sign Library', icon: BookOpen },
  { to: '/model', label: 'Model & evaluation', icon: ChartColumn },
  { to: '/history', label: 'Conversation History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/about', label: 'About Project', icon: Info },
];

export default function Layout() {
  const [compact,setCompact]=useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const { backendOnline, backendError, bootstrap, bootstrapping, toast, dismissToast } = useApp();

  useEffect(() => {
    setMobileOpen(false);
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [location.pathname]);

  const statusPill = (() => {
    if (backendOnline === true) {
      return { className: 'status-pill online', icon: Wifi, text: 'Backend online' };
    }
    if (backendOnline === false) {
      return { className: 'status-pill offline', icon: WifiOff, text: 'Backend offline' };
    }
    return { className: 'status-pill pending', icon: Wifi, text: 'Connecting...' };
  })();
  const StatusIcon = statusPill.icon;

  return (
    <div className={compact ? "app-shell compact":"app-shell"}>
      <Spotlight />
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`} aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <Hand size={24} strokeWidth={2.2} /><AudioLines size={17}/>
          </div>
          <div className="brand-copy">
            <div className="brand-title">
              SignVoice <span>AI</span>
            </div>
            <div className="brand-sub">Indian Sign Language to Speech</div>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={20} />
          </button>
        </div>

        <button className="icon-btn collapse-nav" aria-label="Toggle sidebar" aria-expanded={!compact} onClick={()=>setCompact(!compact)}><Menu size={17}/></button><div className="nav-section-label">Workspace</div>
        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to} title={item.label} aria-label={item.label}
                to={item.to}
                end={item.end}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
              >
                <Icon size={19} strokeWidth={2} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar-foot">
          <div className={`sidebar-status ${backendOnline ? 'online' : 'offline'}`}>
            <span className="status-dot" />
            <div>
              <strong>{backendOnline ? 'Local backend connected' : 'Local backend offline'}</strong>
              <span>Local database</span>
            </div>
          </div>
          <div className="sidebar-privacy">
            <ShieldCheck size={15} />
            <span>Local inference · No raw video saved</span>
          </div>
          <div className="sidebar-version">SignVoice AI v1.0</div>
        </div>
      </aside>

      {mobileOpen && (
        <button
          type="button"
          className="sidebar-backdrop"
          aria-label="Close navigation menu"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <div className="main-area">
        <header className="mobile-topbar">
          <button
            type="button"
            className="icon-btn"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation menu"
          >
            <Menu size={22} />
          </button>
          <div className="mobile-brand">
            <span className="brand-mark small" aria-hidden="true">
              <Hand size={18} />
            </span>
            SignVoice AI
          </div>
          <span className={`status-dot-wrap ${backendOnline ? 'online' : 'offline'}`} aria-label={statusPill.text}>
            <StatusIcon size={18} />
          </span>
        </header>

        <div className="desktop-strip">
          <div className="strip-left">
            <Sparkles size={15} />
            <span>Indian Sign Language · Real-time landmark AI · Local-first</span>
          </div>
          <div className="strip-right">
            <span className="strip-chip">
              <ShieldCheck size={14} /> Private on-device pipeline
            </span>
            <span className={statusPill.className}>
              <StatusIcon size={14} /> {statusPill.text}
            </span>
          </div>
        </div>

        {backendOnline === false && (
          <div className="offline-banner" role="alert">
            <AlertTriangle size={19} />
            <div>
              <strong>Backend is offline.</strong>{' '}
              <span>
                {backendError ||
                  'Start the FastAPI server, then retry. Recognition, training and history need it.'}
              </span>
            </div>
            <button type="button" className="btn btn-sm btn-secondary" onClick={bootstrap} disabled={bootstrapping}>
              {bootstrapping ? 'Retrying...' : 'Retry connection'}
            </button>
          </div>
        )}

        <main id="main-content" className="page-content" tabIndex={-1}>
          <Outlet />
        </main>

        <footer className="page-footer">
          <span>SignVoice AI · Built for accessible communication</span>
          <span>Recognition quality depends on your collected training data.</span>
        </footer>
      </div>

      {toast && (
        <div className={`toast toast-${toast.type || 'info'}`} role="status" aria-live="polite">
          {toast.type === 'error' || toast.type === 'warning' ? (
            <AlertTriangle size={18} />
          ) : (
            <CheckCircle2 size={18} />
          )}
          <span>{toast.message}</span>
          <button type="button" className="toast-close" onClick={dismissToast} aria-label="Dismiss notification">
            <X size={16} />
          </button>
        </div>
      )}
    </div>
  );
}
