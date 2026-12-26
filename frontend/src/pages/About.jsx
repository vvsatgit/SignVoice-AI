import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  BrainCircuit,
  Camera,
  CheckCircle2,
  Code2,
  Database,
  Hand,
  Languages,
  Layers,
  ShieldCheck,
  Sparkles,
  Volume2,
} from 'lucide-react';
import PageHeader from '../components/PageHeader';

const PIPELINE = [
  {
    icon: Camera,
    title: '1 · Webcam capture',
    text: 'The browser opens one webcam stream with permission. Frames stay in the page; raw video is never uploaded or saved.',
    tone: 'cyan',
  },
  {
    icon: Hand,
    title: '2 · MediaPipe landmarks',
    text: 'HandLandmarker finds up to two hands (21 points each), PoseLandmarker finds upper-body posture, and FaceLandmarker finds selected facial points.',
    tone: 'violet',
  },
  {
    icon: Layers,
    title: '3 · Landmark normalisation',
    text: 'Each hand is wrist-centred and scaled by its radius. Pose and face use shoulder coordinates. Left and right use fixed slots; missing blocks become zeros. One frame = 178 numbers.',
    tone: 'green',
  },
  {
    icon: BrainCircuit,
    title: '4 · Temporal LSTM model',
    text: 'The INCLUDE model uses two temporal convolutions followed by a 160-unit LSTM. It reads hand and upper-body features. The original stacked LSTM remains available for smaller vocabularies.',
    tone: 'pink',
  },
  {
    icon: Sparkles,
    title: '5 · Continuous sign segmentation',
    text: 'A rolling buffer, smoothed probabilities, a confidence threshold and a minimum stable time turn the classifier into a sign commit state machine with duplicate suppression and idle-based sentence completion.',
    tone: 'cyan',
  },
  {
    icon: Languages,
    title: '6 · Rule-based sentences',
    text: 'Committed signs become an editable sentence using transparent local rules (for example I, WATER, NEED → "I need water."). Unmatched sequences fall back to literal words.',
    tone: 'violet',
  },
  {
    icon: Volume2,
    title: '7 · Speech & local history',
    text: 'The browser speaks the finished sentence once (English or Tamil where voices exist). Completed translations are saved to SQLite when history saving is enabled.',
    tone: 'green',
  },
];

const STACK = [
  {
    title: 'Frontend',
    items: ['React 19', 'Vite 8', 'React Router', 'Lucide icons', 'MediaPipe Tasks Vision (browser WASM)', 'Web Speech API'],
  },
  {
    title: 'Backend',
    items: ['Python 3.14 (3.12+ supported)', 'FastAPI', 'Uvicorn', 'Pydantic', 'WebSockets', 'SQLite'],
  },
  {
    title: 'Computer vision & ML',
    items: ['MediaPipe Tasks', 'OpenCV', 'NumPy', 'TensorFlow / Keras', 'LSTM classifier', 'scikit-learn evaluation'],
  },
  {
    title: 'Voice & local data',
    items: ['Browser SpeechSynthesis', 'pyttsx3 (optional offline endpoint)', 'SQLite history & settings', 'NPZ landmark dataset'],
  },
];

export default function About() {
  return (
    <div className="page-stack">
      <PageHeader
        eyebrow="About"
        title="About SignVoice AI"
        subtitle="A local-first, end-to-end sign language to speech translator built to make everyday communication more accessible."
      />

      <section className="about-hero card">
        <div>
          <span className="hero-pill">
            <ShieldCheck size={14} /> Local-first · No paid cloud APIs · No identity tracking
          </span>
          <h2>Communication should not stop at a language barrier.</h2>
          <p>
            People who use Indian Sign Language often need an interpreter to talk with people who do not sign.
            SignVoice AI explores how live computer vision and a small temporal neural network can help: the signer
            signs to a webcam, the app recognizes a sequence of signs, turns them into a sentence and speaks it aloud.
          </p>
          <p>
            Check the library for supported labels. Some signs have only two or three test examples. Review the text before speaking.
          </p>
          <div className="hero-actions">
            <Link to="/translator" className="btn btn-primary">
              <Camera size={18} /> Open Live Translator <ArrowRight size={16} />
            </Link>
            <Link to="/training" className="btn btn-secondary">
              <Hand size={18} /> Collect Training Data
            </Link>
          </div>
        </div>
        <div className="about-hero-side">
          <div className="about-fact">
            <strong>20</strong>
            <span>starter ISL vocabulary labels</span>
          </div>
          <div className="about-fact">
            <strong>178</strong>
            <span>landmark features per frame</span>
          </div>
          <div className="about-fact">
            <strong>30</strong>
            <span>frames per motion window</span>
          </div>
          <div className="about-fact">
            <strong>0</strong>
            <span>raw video frames stored</span>
          </div>
        </div>
      </section>

      <section aria-labelledby="pipeline-title">
        <div className="section-heading">
          <h2 id="pipeline-title">How the system works</h2>
          <p>From webcam pixels to spoken words, every step is implemented in this project.</p>
        </div>
        <div className="pipeline-grid">
          {PIPELINE.map((step) => {
            const Icon = step.icon;
            return (
              <article className="card pipeline-step" key={step.title}>
                <div className={`icon-badge ${step.tone}`}>
                  <Icon size={21} />
                </div>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
              </article>
            );
          })}
        </div>
      </section>

      <section aria-labelledby="stack-title">
        <div className="section-heading">
          <h2 id="stack-title">Technology stack</h2>
          <p>Compatible, pinned dependencies that run on CPU without a GPU or paid services.</p>
        </div>
        <div className="stack-grid">
          {STACK.map((group) => (
            <article className="card stack-card" key={group.title}>
              <div className="card-title-group">
                <div className="icon-badge cyan">
                  <Code2 size={19} />
                </div>
                <h3>{group.title}</h3>
              </div>
              <div className="stack-chips">
                {group.items.map((item) => (
                  <span className="stack-chip" key={item}>
                    {item}
                  </span>
                ))}
              </div>
            </article>
          ))}
        </div>
      </section>

      <div className="about-two-col">
        <section className="card about-card" aria-labelledby="real-title">
          <div className="card-title-group">
            <div className="icon-badge green">
              <CheckCircle2 size={20} />
            </div>
            <div>
              <h2 id="real-title">What is implemented and real</h2>
              <p>These parts run actual computation, not simulation.</p>
            </div>
          </div>
          <ul className="check-list">
            <li>Live webcam landmark detection in the browser with MediaPipe Tasks (hands, pose, selected face points).</li>
            <li>Landmark normalisation shared by browser collection, CLI collection, training and live inference.</li>
            <li>Real sample collection to compressed <code>.npz</code> files with label, signer ID, session ID, duration, timestamp and feature format version.</li>
            <li>Leakage-aware train/validation/test splitting by signer or session when at least three groups exist.</li>
            <li>Actual TensorFlow/Keras LSTM training with early stopping, best-checkpoint restore, progress logs, test metrics, confusion matrix and per-class precision/recall/F1.</li>
            <li>Continuous segmentation state machine with confidence threshold, smoothing, minimum stable time, duplicate suppression, unknown rejection and idle-based sentence completion.</li>
            <li>Rule-based English and Tamil sentence generation with editable output and a literal fallback that adds no unstated details.</li>
            <li>Browser text-to-speech with voice, rate, volume and auto-speak controls, plus an optional local pyttsx3 endpoint.</li>
            <li>SQLite conversation history and settings, CSV export, search and deletion.</li>
            <li>Automated backend tests for preprocessing, recognizer state, sentence rules, API endpoints, history and training.</li>
          </ul>
        </section>

        <section className="card about-card" aria-labelledby="limits-title">
          <div className="card-title-group">
            <div className="icon-badge amber">
              <AlertTriangle size={20} />
            </div>
            <div>
              <h2 id="limits-title">Limitations and honest scope</h2>
              <p>Read this before using the app for real communication.</p>
            </div>
          </div>
          <ul className="warning-list">
            <li>
              <strong>Recording-based evaluation.</strong> The included model uses 3,998 real landmark sequences. Signer identities were unavailable. Test accuracy cannot establish performance on a new person.
            </li>
            <li>
              <strong>Continuous recognition is segmented isolated-sign recognition.</strong> It is not a full
              continuous sign language translation model. It works best when signs are made clearly one after another
              with short transitions or pauses.
            </li>
            <li>
              <strong>ISL grammar needs validation.</strong> The English and Tamil sentence rules are transparent starter
              templates. Fluent ISL signers should validate word order, articles, Tamil phrasing and vocabulary.
            </li>
            <li>
              <strong>Limited vocabulary.</strong> Check the library for trained labels. A model trained on a
              handful of samples will overfit and give unreliable predictions.
            </li>
            <li>
              <strong>Speaker and camera dependence.</strong> Lighting, background, hand occlusion, camera angle and
              signer variation affect landmarks. Collect from multiple signers, sessions and lighting conditions.
            </li>
            <li>
              <strong>Voice availability varies.</strong> Browser voices depend on the operating system. Tamil text is
              produced, but a Tamil voice may be missing; the app clearly tells you when that happens.
            </li>
            <li>
              <strong>No identity recognition.</strong> Face landmarks are used as geometric features and for optional
              overlay drawing only. Facial expressions such as eyebrow blendshapes are not classified as grammar.
            </li>
            <li>
              <strong>CPU training is modest.</strong> It works without a GPU but takes longer for large datasets.
            </li>
          </ul>
        </section>
      </div>

      <section className="card about-card" aria-labelledby="data-title">
        <div className="card-title-group">
          <div className="icon-badge violet">
            <Database size={20} />
          </div>
          <div>
            <h2 id="data-title">Dataset, licensing and privacy</h2>
            <p>Where the training data comes from, and how to document it properly.</p>
          </div>
        </div>
        <div className="about-info-grid">
          <div>
            <h3>
              <BookOpen size={17} /> Training data sources
            </h3>
            <p>
              INCLUDE by Sridhar et al., via the MediaPipe landmark conversion by ushnish on Kaggle (CC BY-NC-SA 4.0). The local model uses a filtered subset. Evaluation partitions recordings and may share signers.
            </p>
          </div>
          <div>
            <h3>
              <ShieldCheck size={17} /> Privacy by design
            </h3>
            <p>
              Camera frames are processed in the browser. Only numeric landmarks leave the page. Raw video and audio
              are not stored. Dataset files, the trained model, SQLite history and settings live under{' '}
              <code>backend/data/</code>. Nothing is sent to a third-party AI service, and the app does not attempt to
              identify people. You can disable history saving and delete history at any time.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
