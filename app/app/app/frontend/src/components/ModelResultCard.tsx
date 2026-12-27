import {
  AlertCircle,
  AlertTriangle,
  Check,
  Clock3,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import type {
  ConnectionStatus,
  ModelDefinition,
  ModelResult,
} from "../types";

interface ModelResultCardProps {
  model: ModelDefinition;
  result: ModelResult;
  connection: ConnectionStatus;
  onRetry: () => void;
}

export function ModelResultCard({
  model,
  result,
  connection,
  onRetry,
}: ModelResultCardProps) {
  const statusLabel = {
    idle: "Idle",
    analyzing: "Analyzing…",
    complete: "Complete",
    review_required: "Review required",
    error: "Error",
  }[result.status];
  const connectionLabel = {
    checking: "Checking API",
    online: "API online",
    offline: "API offline",
  }[connection];

  return (
    <article className={`result-card panel status-${result.status}`}>
      <div className="result-card-top">
        <div className="model-identity">
          <span className={`model-mark mark-${model.id}`}><Sparkles size={16} /></span>
          <div>
            <h3>{model.name}</h3>
            <span className={`model-availability availability-${connection}`}>
              <i /> {connectionLabel}
            </span>
          </div>
        </div>
        <span className={`status-pill pill-${result.status}`}>
          <span className="status-dot" />
          {statusLabel}
        </span>
      </div>

      <div className="result-body">
        {result.status === "analyzing" ? (
          <div className="loading-result" aria-label={`${model.name} analyzing`}>
            <div className="skeleton-line skeleton-short" />
            <div className="skeleton-line skeleton-long" />
            <div className="skeleton-bar" />
          </div>
        ) : result.status === "complete" &&
          result.prediction &&
          result.prediction.disease !== null ? (
          <>
            <div className="result-caption"><Check size={13} /> MODEL PREDICTION</div>
            <h4>{result.prediction.disease}</h4>
            <div className="confidence-row">
              <span>Confidence</span>
              <strong>{result.prediction.confidence.toFixed(1)}<small>%</small></strong>
            </div>
            <div
              className="confidence-track"
              role="progressbar"
              aria-label={`${model.name} confidence`}
              aria-valuenow={result.prediction.confidence}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${result.prediction.confidence}%` }} />
            </div>
            <div className="latency"><Clock3 size={13} /> {result.prediction.latencyMs} ms inference</div>
          </>
        ) : result.status === "review_required" && result.prediction ? (
          <div className="review-result">
            <span className="review-icon"><AlertTriangle size={18} /></span>
            <h4>Review required</h4>
            <p>
              Confidence is below this model’s validation-derived review threshold.
              No disease label is issued.
            </p>
            {result.prediction.topPredictions[0] && (
              <p className="candidate-label">
                Top model candidate: {result.prediction.topPredictions[0].disease}
              </p>
            )}
            <div className="confidence-row">
              <span>Prediction confidence</span>
              <strong>{result.prediction.confidence.toFixed(1)}<small>%</small></strong>
            </div>
            <div
              className="confidence-track"
              role="progressbar"
              aria-label={`${model.name} prediction confidence`}
              aria-valuenow={result.prediction.confidence}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${result.prediction.confidence}%` }} />
            </div>
            <div className="latency"><Clock3 size={13} /> {result.prediction.latencyMs} ms inference</div>
          </div>
        ) : result.status === "error" ? (
          <div className="error-result">
            <span className="error-icon"><AlertCircle size={18} /></span>
            <h4>Prediction unavailable</h4>
            <p>{result.error || "Something went wrong while contacting this model."}</p>
            <button className="text-button" type="button" onClick={onRetry}>
              <RotateCcw size={14} /> Try again
            </button>
          </div>
        ) : (
          <div className="idle-result">
            <span className="idle-orb"><Sparkles size={19} /></span>
            <h4>Ready when you are</h4>
            <p>Upload an image to see this model’s prediction.</p>
          </div>
        )}
      </div>

      <div className="result-card-footer">
        <span>MODEL ID</span><code>{model.id}</code>
      </div>
    </article>
  );
}
