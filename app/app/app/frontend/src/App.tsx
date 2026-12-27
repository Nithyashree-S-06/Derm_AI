import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Clock3,
  FlaskConical,
  FolderClock,
  Layers3,
  Settings2,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { ConsensusBar } from "./components/ConsensusBar";
import { ImageUploader } from "./components/ImageUploader";
import { ModelResultCard } from "./components/ModelResultCard";
import { SettingsModal } from "./components/SettingsModal";
import { findConsensus } from "./services/consensus";
import { getBackendHealth, predictModel } from "./services/modelService";
import {
  MODEL_IDS,
  type AnalysisRecord,
  type AppView,
  type BackendHealth,
  type ConnectionStatus,
  type ModelDefinition,
  type ModelId,
  type ModelPrediction,
  type ModelResult,
} from "./types";

const MODELS: ModelDefinition[] = [
  { id: "dinov2", name: "DINO V2", shortName: "DINO V2" },
  { id: "dinov3", name: "DINO V3", shortName: "DINO V3" },
  { id: "siglipv2", name: "SigLIP V2", shortName: "SigLIP V2" },
];

const emptyResults = (): Record<ModelId, ModelResult> => ({
  dinov2: { status: "idle" },
  dinov3: { status: "idle" },
  siglipv2: { status: "idle" },
});

type ModelRunResult =
  | { ok: true; prediction: ModelPrediction }
  | { ok: false; error: string };

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [results, setResults] = useState<Record<ModelId, ModelResult>>(emptyResults);
  const [view, setView] = useState<AppView>("analyze");
  const [showSettings, setShowSettings] = useState(false);
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isRefreshingHealth, setIsRefreshingHealth] = useState(true);
  const [history, setHistory] = useState<AnalysisRecord[]>([]);
  const isAnalyzing = MODEL_IDS.some(
    (modelId) => results[modelId].status === "analyzing",
  );
  const hasFinishedAnalysis = MODEL_IDS.every(
    (modelId) =>
      results[modelId].status === "complete" ||
      results[modelId].status === "review_required" ||
      results[modelId].status === "error",
  );

  const refreshHealth = useCallback(async () => {
    setIsRefreshingHealth(true);
    try {
      setHealth(await getBackendHealth());
      setHealthError(null);
    } catch (error) {
      setHealth(null);
      setHealthError(
        error instanceof Error ? error.message : "Could not reach the backend.",
      );
    } finally {
      setIsRefreshingHealth(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => void refreshHealth(), 15_000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  const completedCount = useMemo(
    () =>
      MODEL_IDS.filter((modelId) =>
        ["complete", "review_required"].includes(results[modelId].status),
      ).length,
    [results],
  );
  const onlineCount = health
    ? MODEL_IDS.filter((modelId) => health.models[modelId].loaded).length
    : 0;

  async function runModel(modelId: ModelId, image: File): Promise<ModelRunResult> {
    setResults((current) => ({
      ...current,
      [modelId]: { status: "analyzing" },
    }));

    try {
      const prediction = await predictModel(modelId, image);
      setResults((current) => ({
        ...current,
        [modelId]: { status: prediction.status, prediction },
      }));
      void refreshHealth();
      return { ok: true, prediction };
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Unexpected model request error.";
      setResults((current) => ({
        ...current,
        [modelId]: { status: "error", error: message },
      }));
      void refreshHealth();
      return { ok: false, error: message };
    }
  }

  async function analyzeImage() {
    if (!file || isAnalyzing) return;
    const image = file;
    setResults({
      dinov2: { status: "analyzing" },
      dinov3: { status: "analyzing" },
      siglipv2: { status: "analyzing" },
    });

    const outcomes = await Promise.allSettled(
      MODEL_IDS.map((modelId) => runModel(modelId, image)),
    );
    const predictions: ModelPrediction[] = [];
    for (const outcome of outcomes) {
      if (outcome.status === "fulfilled" && outcome.value.ok) {
        predictions.push(outcome.value.prediction);
      }
    }

    const consensusDisease = findConsensus(predictions)?.disease;
    const averageConfidence = predictions.length
      ? predictions.reduce((sum, item) => sum + item.confidence, 0) /
        predictions.length
      : undefined;
    setHistory((previous) =>
      [
        {
          id: `${Date.now()}`,
          filename: image.name,
          createdAt: new Date(),
          consensusDisease,
          averageModelConfidence: averageConfidence,
        },
        ...previous,
      ].slice(0, 20),
    );
  }

  function retryModel(modelId: ModelId) {
    if (file) void runModel(modelId, file);
  }

  function navigate(nextView: AppView) {
    setShowSettings(false);
    setView(nextView);
  }

  const connectionLabel = health
    ? `Backend · ${onlineCount}/3 ready`
    : isRefreshingHealth
      ? "Connecting to backend…"
      : "Backend offline";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button
          className="brand"
          type="button"
          onClick={() => navigate("analyze")}
          aria-label="DermAI home"
        >
          <span className="brand-symbol">
            <Sparkles size={19} strokeWidth={2.2} />
          </span>
          <span>
            derm<span>ai</span>
            <small>CLINICAL WORKSPACE</small>
          </span>
        </button>

        <div className="side-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <button
            className={`nav-item${view === "analyze" ? " nav-active" : ""}`}
            onClick={() => navigate("analyze")}
          >
            <Activity size={17} />
            <span>Analyze</span>
            <span className="nav-indicator" />
          </button>
          <button
            className={`nav-item${view === "history" ? " nav-active" : ""}`}
            onClick={() => navigate("history")}
          >
            <FolderClock size={17} />
            <span>History</span>
            {history.length > 0 && (
              <span className="nav-count">{history.length}</span>
            )}
          </button>
          <button className="nav-item" onClick={() => setShowSettings(true)}>
            <Settings2 size={17} />
            <span>API configuration</span>
          </button>
        </nav>

        <div className="sidebar-model-status">
          {MODELS.map((model) => {
            const modelHealth = health?.models[model.id];
            const status: ConnectionStatus = modelHealth
              ? modelHealth.loaded
                ? "online"
                : "offline"
              : isRefreshingHealth
                ? "checking"
                : "offline";
            return (
              <div className="sidebar-model-row" key={model.id}>
                <span className={`connection-dot connection-${status}`} />
                <span>{model.shortName}</span>
                <small>
                  {status === "online"
                    ? "ONLINE"
                    : status === "checking"
                      ? "CHECKING"
                      : "OFFLINE"}
                </small>
              </div>
            );
          })}
        </div>

        <div className="sidebar-spacer" />
        <div className="privacy-card">
          <div className="privacy-icon">
            <ShieldCheck size={16} />
          </div>
          <strong>Private by design</strong>
          <p>Images are processed for this request and aren’t stored by DermAI.</p>
        </div>
        <div className="sidebar-version">
          <span className={`version-dot${health ? "" : " version-offline"}`} />
          {health ? "BACKEND CONNECTED" : "BACKEND OFFLINE"}
          <span>v1.0</span>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <b>/</b>
            <strong>{view === "history" ? "Analysis history" : "Analyze"}</strong>
          </div>
          <div className="topbar-right">
            <span className={`connection-status${health ? "" : " connection-offline"}`}>
              <span />
              {connectionLabel}
            </span>
            <button
              className="avatar-button"
              onClick={() => setShowSettings(true)}
              aria-label="Open API configuration"
            >
              <span>DR</span>
            </button>
          </div>
        </header>

        <div className="workspace-content">
          {view === "analyze" ? (
            <>
              <section className="page-intro">
                <div>
                  <div className="eyebrow intro-eyebrow">
                    <span className="intro-spark">
                      <Sparkles size={12} />
                    </span>
                    AI-ASSISTED IMAGE CLASSIFICATION
                  </div>
                  <h1>Compare model predictions<span>.</span></h1>
                  <p>Compare model outputs and confidence; this tool does not diagnose.</p>
                </div>
                <div className="analysis-counter">
                  <span className="counter-icon">
                    <Layers3 size={17} />
                  </span>
                  <span>
                    <strong>{completedCount} / 3</strong>
                    <small>inferences complete</small>
                  </span>
                </div>
              </section>

              <ImageUploader
                file={file}
                onFileChange={(nextFile) => {
                  setFile(nextFile);
                  setResults(emptyResults());
                }}
                onAnalyze={() => void analyzeImage()}
                isAnalyzing={isAnalyzing}
              />

              {hasFinishedAnalysis && <ConsensusBar results={results} />}

              <section className="models-section">
                <div className="models-heading">
                  <div>
                    <div className="eyebrow">MODEL OUTPUTS</div>
                    <h2>Prediction comparison</h2>
                  </div>
                  <div className="models-note">
                    <span className="live-dot" />
                    Parallel analysis <i /> 3 models
                  </div>
                </div>
                <div className="result-grid">
                  {MODELS.map((model) => (
                    <ModelResultCard
                      key={model.id}
                      model={model}
                      result={results[model.id]}
                      connection={getModelConnection(
                        health,
                        model.id,
                        isRefreshingHealth,
                      )}
                      onRetry={() => retryModel(model.id)}
                    />
                  ))}
                </div>
              </section>
              <div className="disclaimer">
                <ShieldCheck size={14} />
                <span>
                  DermAI provides AI-assisted image classification for research
                  and educational purposes. Predictions are not a substitute for
                  professional dermatological examination, diagnosis, or medical
                  advice.
                </span>
                <button onClick={() => setShowSettings(true)}>
                  About this tool <ArrowUpRight size={12} />
                </button>
              </div>
            </>
          ) : (
            <HistoryPage history={history} onAnalyze={() => navigate("analyze")} />
          )}
        </div>
      </main>

      <nav className="mobile-nav" aria-label="Mobile navigation">
        <button
          className={view === "analyze" ? "mobile-nav-active" : ""}
          onClick={() => navigate("analyze")}
        >
          <Activity size={17} />
          <span>Analyze</span>
        </button>
        <button
          className={view === "history" ? "mobile-nav-active" : ""}
          onClick={() => navigate("history")}
        >
          <FolderClock size={17} />
          <span>History</span>
        </button>
        <button
          className={showSettings ? "mobile-nav-active" : ""}
          onClick={() => setShowSettings(true)}
        >
          <Settings2 size={17} />
          <span>API config</span>
        </button>
      </nav>

      {showSettings && (
        <SettingsModal
          health={health}
          healthError={healthError}
          isRefreshing={isRefreshingHealth}
          onRefresh={() => void refreshHealth()}
          onClose={() => setShowSettings(false)}
        />
      )}
    </div>
  );
}

function getModelConnection(
  health: BackendHealth | null,
  modelId: ModelId,
  isChecking: boolean,
): ConnectionStatus {
  if (health) return health.models[modelId].loaded ? "online" : "offline";
  return isChecking ? "checking" : "offline";
}

function HistoryPage({
  history,
  onAnalyze,
}: {
  history: AnalysisRecord[];
  onAnalyze: () => void;
}) {
  return (
    <>
      <section className="page-intro history-intro">
        <div>
          <div className="eyebrow intro-eyebrow">
            <span className="intro-spark">
              <Clock3 size={12} />
            </span>
            YOUR WORKSPACE
          </div>
          <h1>Analysis history<span>.</span></h1>
          <p>Recent model comparisons from this session.</p>
        </div>
        <button className="button button-primary" onClick={onAnalyze}>
          <FlaskConical size={16} /> New analysis
        </button>
      </section>
      <section className="history-panel panel">
        <div className="history-table-head">
          <span>IMAGE</span>
          <span>DATE &amp; TIME</span>
          <span>CONSENSUS LABEL</span>
          <span>AVG. MODEL CONFIDENCE</span>
        </div>
        {history.length ? (
          history.map((record) => (
            <div className="history-row" key={record.id}>
              <span className="history-file">
                <span>
                  <Layers3 size={15} />
                </span>
                {record.filename}
              </span>
              <span>
                {record.createdAt.toLocaleString([], {
                  dateStyle: "medium",
                  timeStyle: "short",
                })}
              </span>
              <span>{record.consensusDisease || "Review required"}</span>
              <span>
                {record.averageModelConfidence !== undefined
                  ? `${record.averageModelConfidence.toFixed(1)}%`
                  : "—"}
              </span>
            </div>
          ))
        ) : (
          <div className="history-empty">
            <span>
              <FolderClock size={21} />
            </span>
            <strong>No analyses yet</strong>
            <p>Your recent comparisons will appear here for this session.</p>
            <button
              className="button button-secondary button-small"
              onClick={onAnalyze}
            >
              Start an analysis
            </button>
          </div>
        )}
      </section>
      <div className="disclaimer">
        <ShieldCheck size={14} />
        <span>
          DermAI provides AI-assisted image classification for research and
          educational purposes. Predictions are not a substitute for
          professional dermatological examination, diagnosis, or medical advice.
        </span>
      </div>
    </>
  );
}
