import { Activity, RefreshCw, X } from "lucide-react";
import { API_BASE_URL } from "../services/modelService";
import { MODEL_IDS, type BackendHealth, type ModelId } from "../types";

interface SettingsModalProps {
  health: BackendHealth | null;
  healthError: string | null;
  isRefreshing: boolean;
  onRefresh: () => void;
  onClose: () => void;
}

const MODEL_NAMES: Record<ModelId, string> = {
  dinov2: "DINO V2",
  dinov3: "DINO V3",
  siglipv2: "SigLIP V2",
};

const PREDICTION_PATHS: Record<ModelId, string> = {
  dinov2: "/api/predict/dinov2",
  dinov3: "/api/predict/dinov3",
  siglipv2: "/api/predict/siglipv2",
};

const NOTEBOOK_PATHS: Record<ModelId, string> = {
  dinov2: String.raw`C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv2_Skin_Disease_Classification.ipynb`,
  dinov3: String.raw`C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv3_ViT_S16_Skin_Disease_Classification.ipynb`,
  siglipv2: String.raw`C:\Code1\SigLIP2_Skin_Disease_Classification.ipynb`,
};

export function SettingsModal({
  health,
  healthError,
  isRefreshing,
  onRefresh,
  onClose,
}: SettingsModalProps) {
  const serverLabel = health
    ? health.status === "online"
      ? "Online"
      : "Connected · Some models unavailable"
    : isRefreshing
      ? "Checking connection…"
      : "Offline";

  return (
    <div
      className="settings-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="settings-panel panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
      >
        <header className="settings-header">
          <div>
            <span className="eyebrow">BACKEND CONNECTION</span>
            <h2 id="settings-title">Model status &amp; sources</h2>
            <p>Live readiness and provenance for each configured model.</p>
          </div>
          <button
            className="icon-button"
            onClick={onClose}
            aria-label="Close settings"
          >
            <X size={18} />
          </button>
        </header>

        <section className="backend-connection-card">
          <div className={`backend-connection-icon${health ? " is-online" : ""}`}>
            <Activity size={17} />
          </div>
          <div className="backend-connection-copy">
            <strong>{serverLabel}</strong>
            <code>{API_BASE_URL}</code>
          </div>
          <button
            className="icon-button refresh-health"
            onClick={onRefresh}
            disabled={isRefreshing}
            title="Refresh backend status"
            aria-label="Refresh backend status"
          >
            <RefreshCw size={15} className={isRefreshing ? "spin-icon" : ""} />
          </button>
        </section>
        {healthError && (
          <p className="health-error" role="status">{healthError}</p>
        )}

        <div className="model-source-list">
          {MODEL_IDS.map((modelId) => {
            const modelHealth = health?.models[modelId];
            const isOnline = modelHealth?.loaded ?? false;
            const notebookPath =
              health?.notebook_paths[modelId] ||
              modelHealth?.notebook_path ||
              NOTEBOOK_PATHS[modelId];

            return (
              <article className="model-source-card" key={modelId}>
                <div className="model-source-heading">
                  <strong>{MODEL_NAMES[modelId]}</strong>
                  <span className={`source-status${isOnline ? " source-online" : ""}`}>
                    <i />
                    {isOnline ? "Online" : health ? "Offline" : "Unknown"}
                  </span>
                </div>
                <div className="source-row">
                  <span>API ROUTE</span>
                  <code>{PREDICTION_PATHS[modelId]}</code>
                </div>
                <div className="source-row source-path-row">
                  <span>TRAINING NOTEBOOK</span>
                  <code title={notebookPath}>{notebookPath}</code>
                </div>
                {modelHealth?.dataset_directory && (
                  <div className="source-row source-path-row">
                    <span>TRAINING DATASET</span>
                    <code title={modelHealth.dataset_directory}>
                      {modelHealth.dataset_directory}
                    </code>
                  </div>
                )}
                {modelHealth?.image_directory && (
                  <div className="source-row source-path-row">
                    <span>IMAGE DIRECTORY</span>
                    <code title={modelHealth.image_directory}>
                      {modelHealth.image_directory}
                    </code>
                  </div>
                )}
                {modelHealth?.loaded && (
                  <>
                    <div className="source-row">
                      <span>CLASS MAPPING</span>
                      <code>
                        {modelHealth.class_mapping_verified
                          ? `Verified · ${modelHealth.class_count} classes`
                          : "Unverified"}
                      </code>
                    </div>
                    <div className="source-row">
                      <span>REVIEW THRESHOLD</span>
                      <code>{modelHealth.confidence_threshold.toFixed(1)}% confidence</code>
                    </div>
                    {modelHealth.architecture && (
                      <div className="source-row source-path-row">
                        <span>ARCHITECTURE</span>
                        <code title={modelHealth.architecture}>
                          {modelHealth.architecture}
                        </code>
                      </div>
                    )}
                    {modelHealth.split_configuration && (
                      <div className="source-row source-path-row">
                        <span>TRAIN / VALIDATION</span>
                        <code title={modelHealth.split_configuration}>
                          {modelHealth.split_configuration}
                        </code>
                      </div>
                    )}
                    {modelHealth.class_mapping_source && (
                      <div className="source-row source-path-row">
                        <span>CLASS MAP SOURCE</span>
                        <code title={modelHealth.class_mapping_source}>
                          {modelHealth.class_mapping_source}
                        </code>
                      </div>
                    )}
                    {modelHealth.preprocessing && (
                      <div className="source-row source-path-row">
                        <span>PREPROCESSING</span>
                        <code title={modelHealth.preprocessing}>
                          {modelHealth.preprocessing}
                        </code>
                      </div>
                    )}
                    {modelHealth.input_dimensions && (
                      <div className="source-row">
                        <span>INPUT / FEATURES</span>
                        <code>
                          RGB {modelHealth.input_dimensions.width}×
                          {modelHealth.input_dimensions.height} ·{" "}
                          {modelHealth.input_dimensions.feature_dimension} features
                        </code>
                      </div>
                    )}
                    <details className="source-classes">
                      <summary>Verified class order ({modelHealth.class_count})</summary>
                      <ol>
                        {modelHealth.classes.map((className) => (
                          <li key={className}>{className}</li>
                        ))}
                      </ol>
                    </details>
                  </>
                )}
                {modelHealth?.artifact_paths.map((artifactPath) => (
                  <div className="source-row source-path-row" key={artifactPath}>
                    <span>INFERENCE ARTIFACT</span>
                    <code title={artifactPath}>{artifactPath}</code>
                  </div>
                ))}
                {modelHealth?.error && (
                  <p className="source-error">{modelHealth.error}</p>
                )}
              </article>
            );
          })}
        </div>

        <p className="model-limit-note">
          Low-confidence outputs are flagged for review. DermAI does not implement
          a validated out-of-distribution detector, so an unfamiliar image may
          still receive a confident model output.
        </p>
        <div className="settings-foot">
          <span>
            <i className={`status-dot${health ? " status-dot-online" : ""}`} />
            Health checks refresh every 15 seconds
          </span>
          <button
            className="button button-primary button-small"
            onClick={onClose}
          >
            Done
          </button>
        </div>
      </section>
    </div>
  );
}
