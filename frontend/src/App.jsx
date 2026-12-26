import { Link, Route, Routes } from 'react-router-dom';
import { AppProvider } from './context/AppContext';
import Layout from './components/Layout';
import ModelReport from './pages/ModelReport';
import Dashboard from './pages/Dashboard';
import LiveTranslator from './pages/LiveTranslator';
import SignTraining from './pages/SignTraining';
import SignLibrary from './pages/SignLibrary';
import History from './pages/History';
import Settings from './pages/Settings';
import About from './pages/About';

function NotFound() {
  return (
    <div className="card empty-state not-found">
      <div className="empty-icon">404</div>
      <strong>Page not found</strong>
      <p>The page you asked for does not exist in SignVoice AI.</p>
      <Link to="/" className="btn btn-primary btn-sm">
        Back to Dashboard
      </Link>
    </div>
  );
}

export default function App() {
  return (
    <AppProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="translator" element={<LiveTranslator />} />
          <Route path="model" element={<ModelReport />} />
          <Route path="training" element={<SignTraining />} />
          <Route path="library" element={<SignLibrary />} />
          <Route path="history" element={<History />} />
          <Route path="settings" element={<Settings />} />
          <Route path="about" element={<About />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </AppProvider>
  );
}
