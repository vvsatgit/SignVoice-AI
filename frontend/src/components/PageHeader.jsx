import { useEffect } from 'react';

export default function PageHeader({ title, subtitle, eyebrow, actions }) {
  useEffect(() => {
    document.title = `${title} · SignVoice AI`;
  }, [title]);

  return (
    <div className="page-header">
      <div className="page-header-text">
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  );
}
