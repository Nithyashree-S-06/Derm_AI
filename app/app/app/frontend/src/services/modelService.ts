import {
  type BackendHealth,
  type InputDimensions,
  type ModelId,
  type ModelHealth,
  type ModelPrediction,
} from "../types";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const REQUEST_TIMEOUT_MS = 30_000;
const HEALTH_TIMEOUT_MS = 5_000;

const MODEL_ENDPOINTS: Record<ModelId, string> = {
  dinov2: "/api/predict/dinov2",
  dinov3: "/api/predict/dinov3",
  siglipv2: "/api/predict/siglipv2",
};

export async function getBackendHealth(): Promise<BackendHealth> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(
    () => controller.abort(),
    HEALTH_TIMEOUT_MS,
  );
  try {
    const response = await fetch(`${API_BASE_URL}/api/health`, {
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`Health check failed (${response.status} ${response.statusText}).`);
    }
    return parseHealth(await response.json());
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error("Backend health check timed out.");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export async function predictModel(
  modelId: ModelId,
  image: File,
): Promise<ModelPrediction> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(
    () => controller.abort(),
    REQUEST_TIMEOUT_MS,
  );
  const formData = new FormData();
  formData.append("image", image);

  try {
    const response = await fetch(`${API_BASE_URL}${MODEL_ENDPOINTS[modelId]}`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(getErrorMessage(payload, response.status, response.statusText));
    }
    return parsePrediction(payload);
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error("This model request timed out after 30 seconds.");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

function parsePrediction(payload: unknown): ModelPrediction {
  if (
    typeof payload !== "object" ||
    payload === null ||
    !("model" in payload) ||
    !("disease" in payload) ||
    !("disease_id" in payload) ||
    !("confidence" in payload) ||
    !("confidence_threshold" in payload) ||
    !("latency_ms" in payload) ||
    !("status" in payload) ||
    !("predicted_class_index" in payload) ||
    !("top_predictions" in payload) ||
    !("model_version" in payload) ||
    !("class_mapping_verified" in payload) ||
    !("class_mapping_id" in payload) ||
    typeof payload.model !== "string" ||
    (payload.disease !== null && typeof payload.disease !== "string") ||
    (payload.disease_id !== null && typeof payload.disease_id !== "string") ||
    typeof payload.confidence !== "number" ||
    !Number.isFinite(payload.confidence) ||
    payload.confidence < 0 ||
    payload.confidence > 100 ||
    typeof payload.confidence_threshold !== "number" ||
    !Number.isFinite(payload.confidence_threshold) ||
    payload.confidence_threshold < 0 ||
    payload.confidence_threshold > 100 ||
    typeof payload.latency_ms !== "number" ||
    !Number.isFinite(payload.latency_ms) ||
    payload.latency_ms < 0 ||
    (payload.status !== "complete" && payload.status !== "review_required") ||
    typeof payload.predicted_class_index !== "number" ||
    !Number.isInteger(payload.predicted_class_index) ||
    payload.predicted_class_index < 0 ||
    !Array.isArray(payload.top_predictions) ||
    typeof payload.model_version !== "string" ||
    typeof payload.class_mapping_verified !== "boolean" ||
    typeof payload.class_mapping_id !== "string"
  ) {
    throw new Error("The prediction response did not match the API response contract.");
  }

  if (
    (payload.status === "complete" &&
      (typeof payload.disease !== "string" ||
        typeof payload.disease_id !== "string" ||
        !payload.class_mapping_verified)) ||
    (payload.status === "review_required" &&
      (payload.disease !== null || payload.disease_id !== null))
  ) {
    throw new Error("The prediction response has an invalid review status.");
  }

  const topPredictions = payload.top_predictions.map(parseTopPrediction);
  return {
    model: payload.model,
    disease: payload.disease,
    diseaseId: payload.disease_id,
    confidence: payload.confidence,
    confidenceThreshold: payload.confidence_threshold,
    latencyMs: payload.latency_ms,
    status: payload.status,
    predictedClassIndex: payload.predicted_class_index,
    topPredictions,
    modelVersion: payload.model_version,
    classMappingVerified: payload.class_mapping_verified,
    classMappingId: payload.class_mapping_id,
  };
}

function parseTopPrediction(value: unknown) {
  if (
    !isRecord(value) ||
    typeof value.disease !== "string" ||
    typeof value.disease_id !== "string" ||
    typeof value.class_index !== "number" ||
    !Number.isInteger(value.class_index) ||
    value.class_index < 0 ||
    typeof value.confidence !== "number" ||
    !Number.isFinite(value.confidence) ||
    value.confidence < 0 ||
    value.confidence > 100
  ) {
    throw new Error("The prediction response contains an invalid top prediction.");
  }
  return {
    disease: value.disease,
    diseaseId: value.disease_id,
    classIndex: value.class_index,
    confidence: value.confidence,
  };
}

function parseHealth(payload: unknown): BackendHealth {
  if (!isRecord(payload)) {
    throw new Error("The backend health response did not match its contract.");
  }
  const status = payload.status;
  const modelsSource = payload.models;
  const notebookSource = payload.notebook_paths;
  if (
    (status !== "online" && status !== "degraded") ||
    !isRecord(modelsSource) ||
    !isRecord(notebookSource)
  ) {
    throw new Error("The backend health response did not match its contract.");
  }

  const readNotebookPath = (modelId: ModelId) => {
    const path = notebookSource[modelId];
    if (typeof path !== "string") {
      throw new Error(`Backend health response is missing the ${modelId} notebook path.`);
    }
    return path;
  };
  const readModel = (modelId: ModelId): ModelHealth => {
    const value = modelsSource[modelId];
    if (
      !isRecord(value) ||
      typeof value.model !== "string" ||
      typeof value.loaded !== "boolean" ||
      (value.status !== "online" && value.status !== "offline") ||
      typeof value.notebook_path !== "string" ||
      !Array.isArray(value.artifact_paths) ||
      typeof value.class_count !== "number" ||
      !Number.isInteger(value.class_count) ||
      !Array.isArray(value.classes) ||
      typeof value.class_mapping_verified !== "boolean" ||
      (value.class_mapping_id !== null &&
        typeof value.class_mapping_id !== "string") ||
      typeof value.confidence_threshold !== "number" ||
      (value.model_version !== null && typeof value.model_version !== "string") ||
      (value.preprocessing !== null && typeof value.preprocessing !== "string") ||
      (value.dataset_directory !== null &&
        typeof value.dataset_directory !== "string") ||
      (value.image_directory !== null && typeof value.image_directory !== "string") ||
      (value.split_configuration !== null &&
        typeof value.split_configuration !== "string") ||
      (value.architecture !== null && typeof value.architecture !== "string") ||
      (value.class_mapping_source !== null &&
        typeof value.class_mapping_source !== "string") ||
      (value.error !== null && typeof value.error !== "string")
    ) {
      throw new Error(`Backend health response contains invalid ${modelId} status.`);
    }
    const artifactPaths: string[] = [];
    for (const path of value.artifact_paths) {
      if (typeof path !== "string") {
        throw new Error(`Backend health response contains invalid ${modelId} artifact paths.`);
      }
      artifactPaths.push(path);
    }
    const classes: string[] = [];
    for (const className of value.classes) {
      if (typeof className !== "string") {
        throw new Error(`Backend health response contains invalid ${modelId} classes.`);
      }
      classes.push(className);
    }
    const dimensions = value.input_dimensions;
    let inputDimensions: InputDimensions | null = null;
    if (dimensions !== null) {
      if (
        !isRecord(dimensions) ||
        typeof dimensions.channels !== "number" ||
        typeof dimensions.height !== "number" ||
        typeof dimensions.width !== "number" ||
        typeof dimensions.feature_dimension !== "number"
      ) {
        throw new Error(`Backend health response contains invalid ${modelId} dimensions.`);
      }
      inputDimensions = {
        channels: dimensions.channels,
        height: dimensions.height,
        width: dimensions.width,
        feature_dimension: dimensions.feature_dimension,
      };
    }
    return {
      model: value.model,
      loaded: value.loaded,
      status: value.status,
      notebook_path: value.notebook_path,
      artifact_paths: artifactPaths,
      class_count: value.class_count,
      classes,
      class_mapping_verified: value.class_mapping_verified,
      class_mapping_id: value.class_mapping_id,
      confidence_threshold: value.confidence_threshold,
      model_version: value.model_version,
      preprocessing: value.preprocessing,
      dataset_directory: value.dataset_directory,
      image_directory: value.image_directory,
      split_configuration: value.split_configuration,
      architecture: value.architecture,
      class_mapping_source: value.class_mapping_source,
      input_dimensions: inputDimensions,
      error: value.error,
    };
  };

  const models = {
    dinov2: readModel("dinov2"),
    dinov3: readModel("dinov3"),
    siglipv2: readModel("siglipv2"),
  };
  const notebook_paths = {
    dinov2: readNotebookPath("dinov2"),
    dinov3: readNotebookPath("dinov3"),
    siglipv2: readNotebookPath("siglipv2"),
  };
  return { status, models, notebook_paths };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function getErrorMessage(payload: unknown, status: number, statusText: string) {
  if (
    typeof payload === "object" &&
    payload !== null &&
    "detail" in payload &&
    typeof payload.detail === "string"
  ) {
    return payload.detail;
  }
  return `Prediction failed (${status} ${statusText}).`;
}
