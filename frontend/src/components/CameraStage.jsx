import { CameraOff, Loader2 } from 'lucide-react';

/**
 * Webcam preview plus mirrored landmark overlay canvas.
 * The video element stays mounted even while the camera is off so refs are stable.
 */
export default function CameraStage({
  videoRef,
  canvasRef,
  isStreaming,
  isStarting,
  placeholderTitle = 'Camera is off',
  placeholderText = 'Start the camera to see the live preview and landmark overlay.',
  loadingText = 'Starting camera and loading landmark models...',
  children,
  ariaLabel = 'Live webcam preview with landmark overlay',
}) {
  return (
    <div className={`camera-stage ${isStreaming ? 'is-live' : ''}`}>
      <video
        ref={videoRef}
        className="camera-media"
        muted
        playsInline
        autoPlay
        aria-label={ariaLabel}
      />
      <canvas ref={canvasRef} className="camera-media camera-overlay" aria-hidden="true" />

      {!isStreaming && !isStarting && (
        <div className="camera-placeholder">
          <div className="camera-placeholder-icon">
            <CameraOff size={30} />
          </div>
          <strong>{placeholderTitle}</strong>
          <span>{placeholderText}</span>
        </div>
      )}

      {isStarting && (
        <div className="camera-placeholder">
          <Loader2 size={32} className="spin" />
          <strong>Starting camera...</strong>
          <span>{loadingText}</span>
        </div>
      )}

      {children && <div className="camera-children">{children}</div>}
    </div>
  );
}
