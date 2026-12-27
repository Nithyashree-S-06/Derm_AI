import { useEffect, useRef, useState } from "react";
import { FileImage, ImagePlus, RefreshCw, Upload, X } from "lucide-react";

interface ImageUploaderProps {
  file: File | null;
  onFileChange: (file: File | null) => void;
  onAnalyze: () => void;
  isAnalyzing: boolean;
}

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_FILE_SIZE = 15 * 1024 * 1024;

export function ImageUploader({
  file,
  onFileChange,
  onAnalyze,
  isAnalyzing,
}: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(candidate?: File) {
    if (!candidate) return;
    if (!ACCEPTED_TYPES.includes(candidate.type)) {
      setValidationError("Choose a JPG, PNG, or WebP image.");
      return;
    }
    if (candidate.size > MAX_FILE_SIZE) {
      setValidationError("Images must be smaller than 15 MB.");
      return;
    }
    setValidationError("");
    onFileChange(candidate);
  }

  return (
    <section className="upload-card panel">
      <div className="section-heading">
        <div>
          <div className="eyebrow">IMAGE INPUT</div>
          <h2>Start a new analysis</h2>
          <p>Upload a clear skin image to compare predictions across models.</p>
        </div>
        <div className="upload-step" aria-label="Step 1 of 2">
          <span>01</span> / 02
        </div>
      </div>

      {file ? (
        <div className="selected-file">
          <div className="preview-wrap">
            <img src={previewUrl} alt="Selected skin image" />
            <span className="preview-tag"><FileImage size={12} /> PREVIEW</span>
          </div>
          <div className="file-details">
            <span className="file-label">READY TO ANALYZE</span>
            <strong title={file.name}>{file.name}</strong>
            <span>{formatBytes(file.size)} <i /> {file.type.split("/")[1]?.toUpperCase()}</span>
          </div>
          <div className="file-actions">
            <button
              className="button button-secondary button-small"
              onClick={() => inputRef.current?.click()}
              type="button"
              disabled={isAnalyzing}
            >
              <RefreshCw size={15} /> Replace
            </button>
            <button
              className="icon-button clear-file"
              type="button"
              title="Clear selected image"
              aria-label="Clear selected image"
              onClick={() => onFileChange(null)}
              disabled={isAnalyzing}
            >
              <X size={17} />
            </button>
          </div>
          <button
            className="button button-primary analyze-button"
            type="button"
            onClick={onAnalyze}
            disabled={isAnalyzing}
          >
            {isAnalyzing ? <span className="button-spinner" /> : <ImagePlus size={17} />}
            {isAnalyzing ? "Analyzing models…" : "Analyze & Compare"}
          </button>
        </div>
      ) : (
        <button
          type="button"
          className={`drop-zone${isDragging ? " is-dragging" : ""}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setIsDragging(false);
            chooseFile(event.dataTransfer.files[0]);
          }}
          aria-label="Choose or drop a skin image"
        >
          <span className="drop-icon"><Upload size={21} /></span>
          <span className="drop-title">Drop your image here, or <b>browse files</b></span>
          <span className="drop-caption">JPG, PNG or WebP <i /> Max 15 MB</span>
        </button>
      )}

      {validationError && <p className="validation-error" role="alert">{validationError}</p>}
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        hidden
        onChange={(event) => {
          chooseFile(event.target.files?.[0]);
          event.target.value = "";
        }}
      />
      {file && (
        <button
          className="visually-hidden"
          type="button"
          onClick={() => inputRef.current?.click()}
        >
          <Upload size={14} /> Upload another image
        </button>
      )}
    </section>
  );
}

function formatBytes(bytes: number) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
