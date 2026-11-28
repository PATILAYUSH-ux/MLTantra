"use client";

import { ChangeEvent, FormEvent, useMemo, useState } from "react";
import Link from "next/link";

const MAX_FILE_BYTES = 4 * 1024 * 1024;
const MAX_FILE_LABEL = "4 MB";
const DATA_LIMIT_LABEL = "10,000 rows · 50 columns";

type Task = "classification" | "regression" | "forecasting";
type Panel = "overview" | "results" | "predictions" | "logs";

type Preview = {
  rows: number;
  columns: string[];
  types: Record<string, string>;
  missing_cells: number;
  preview: Record<string, unknown>[];
};

type RunResult = {
  task: Task;
  target: string;
  best: string;
  scores: Record<string, number>;
  metrics: Record<string, number | null>;
  importance: Record<string, number>;
  predictions: Record<string, unknown>[];
  forecast: Record<string, unknown>[] | null;
  logs: {
    agent: string;
    evidence: Record<string, unknown>;
    time: string;
    advisor?: string | null;
  }[];
};

async function postForm<T>(path: string, form: FormData): Promise<T> {
  const response = await fetch(`/api/backend/${path}`, {
    method: "POST",
    body: form,
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    const detail = payload && typeof payload === "object" && "detail" in payload
      && typeof payload.detail === "string"
      ? payload.detail
      : undefined;
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  return payload as T;
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function ResultTable({ rows }: { rows: Record<string, unknown>[] }) {
  if (!rows.length) return <p className="muted">No rows to display.</p>;
  const columns = Object.keys(rows[0]);
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr>
        </thead>
        <tbody>
          {rows.slice(0, 20).map((row, index) => (
            <tr key={index}>
              {columns.map((column) => <td key={column}>{displayValue(row[column])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > 20 && <p className="table-note">Showing the first 20 of {rows.length} rows.</p>}
    </div>
  );
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [task, setTask] = useState<Task>("classification");
  const [target, setTarget] = useState("");
  const [dateColumn, setDateColumn] = useState("");
  const [excluded, setExcluded] = useState<string[]>([]);
  const [objective, setObjective] = useState("");
  const [useAdvisor, setUseAdvisor] = useState(false);
  const [reviewed, setReviewed] = useState(false);
  const [folds, setFolds] = useState(3);
  const [testSize, setTestSize] = useState(20);
  const [randomState, setRandomState] = useState(42);
  const [result, setResult] = useState<RunResult | null>(null);
  const [activePanel, setActivePanel] = useState<Panel>("overview");
  const [batchRows, setBatchRows] = useState('[{"age": 35, "monthly_spend": 3500, "visits": 7, "plan": "basic"}]');
  const [batchPredictions, setBatchPredictions] = useState<unknown[] | null>(null);
  const [busy, setBusy] = useState<"preview" | "run" | "predict" | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const targetOptions = useMemo(() => preview?.columns ?? [], [preview]);
  const featureOptions = targetOptions.filter((column) => column !== target);

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    setError("");
    setNotice("");
    setPreview(null);
    setResult(null);
    setBatchPredictions(null);
    setFile(null);
    if (!selected) return;
    if (selected.size > MAX_FILE_BYTES) {
      setError(`CSV files must be ${MAX_FILE_LABEL} or smaller on Vercel.`);
      event.target.value = "";
      return;
    }
    setFile(selected);
    setBusy("preview");
    try {
      const form = new FormData();
      form.set("file", selected);
      const data = await postForm<Preview>("preview", form);
      setPreview(data);
      setTarget(data.columns[0] ?? "");
      setDateColumn(data.columns.find((column) => column !== data.columns[0]) ?? "");
      setNotice("CSV is ready. Review the target and feature settings before running.");
    } catch (reason) {
      setFile(null);
      setError(reason instanceof Error ? reason.message : "Could not read the CSV.");
    } finally {
      setBusy(null);
    }
  }

  function updateTask(nextTask: Task) {
    setTask(nextTask);
    setResult(null);
    setBatchPredictions(null);
    setExcluded([]);
  }

  function makeWorkflowForm(): FormData {
    const form = new FormData();
    if (!file) throw new Error("Upload a CSV file first.");
    form.set("file", file);
    form.set("task", task);
    form.set("target", target);
    form.set("date_column", task === "forecasting" ? dateColumn : "");
    form.set("horizon", "12");
    form.set("exclude", JSON.stringify(task === "forecasting" ? [] : excluded));
    form.set("use_advisor", String(useAdvisor));
    form.set("cv_folds", String(folds));
    form.set("test_size", String(testSize / 100));
    form.set("random_state", String(randomState));
    return form;
  }

  async function runWorkflow(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setNotice("");
    setResult(null);
    setBatchPredictions(null);
    if (!objective.trim()) {
      setError("Describe the business objective before running the workflow.");
      return;
    }
    if (!reviewed) {
      setError("Confirm that you reviewed the target and feature suitability.");
      return;
    }
    setBusy("run");
    try {
      const data = await postForm<RunResult>("run", makeWorkflowForm());
      setResult(data);
      setActivePanel("results");
      setNotice("Workflow completed. Review the holdout results before using the model.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The workflow failed.");
    } finally {
      setBusy(null);
    }
  }

  async function runBatchPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setNotice("");
    setBatchPredictions(null);
    if (task === "forecasting") {
      setError("Batch predictions are available for classification and regression.");
      return;
    }
    setBusy("predict");
    try {
      const form = makeWorkflowForm();
      form.set("rows", batchRows);
      const data = await postForm<{ predictions: unknown[] }>("batch-predict", form);
      setBatchPredictions(data.predictions);
      setNotice("Predictions are ready. This request re-runs the workflow on the uploaded CSV.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not create predictions.");
    } finally {
      setBusy(null);
    }
  }

  function toggleExcluded(column: string) {
    setExcluded((current) =>
      current.includes(column)
        ? current.filter((value) => value !== column)
        : [...current, column],
    );
  }

  const importance = Object.entries(result?.importance ?? {}).sort((a, b) => b[1] - a[1]);
  const maxImportance = Math.max(...importance.map(([, value]) => Math.abs(value)), 0.0001);

  return (
    <main className="shell">
      <header className="topbar">
        <Link className="brand" href="/" aria-label="MLTantra AI home">
          <span className="brand-mark">M</span>
          <span>MLTantra <b>AI</b></span>
        </Link>
        <div className="topbar-right">
          <span className="status-dot" />
          <span>Agentic ML Studio</span>
          <span className="version-pill">Vercel edition</span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow">FROM RAW DATA TO DEPLOYED INTELLIGENCE</p>
          <h1>Make your data<br /><span>work smarter.</span></h1>
          <p className="hero-description">
            Explore a dataset, compare bounded model candidates, and review holdout results in one guided workflow.
          </p>
          <div className="hero-points">
            <span><i>01</i> Data intelligence</span>
            <span><i>02</i> Model evaluation</span>
            <span><i>03</i> Human review</span>
          </div>
        </div>
        <div className="hero-card">
          <div className="hero-card-top">
            <span className="card-kicker">WORKFLOW STATUS</span>
            <span className="live-badge"><span /> READY</span>
          </div>
          <div className="workflow-visual" aria-hidden="true">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="orbit-center">ML</div>
            <span className="orbit-node node-a">DATA</span>
            <span className="orbit-node node-b">MODEL</span>
            <span className="orbit-node node-c">REVIEW</span>
          </div>
          <p className="hero-card-title">A measured path to insight</p>
          <p className="hero-card-description">Validation, holdout metrics, and operator review stay in the loop.</p>
        </div>
      </section>

      <section className="workspace">
        <aside className="setup-panel">
          <div className="section-heading">
            <div>
              <p className="eyebrow">01 / INPUT</p>
              <h2>Project setup</h2>
            </div>
            <span className="step-number">01</span>
          </div>

          <label className="upload-zone">
            <input type="file" accept=".csv,text/csv" onChange={handleFileChange} />
            <span className="upload-icon" aria-hidden="true">↑</span>
            <strong>{file ? file.name : "Drop a CSV or browse files"}</strong>
            <span>{busy === "preview" ? "Reading dataset..." : `CSV · up to ${MAX_FILE_LABEL} · ${DATA_LIMIT_LABEL}`}</span>
            {preview && <span className="file-ready">{preview.rows.toLocaleString()} rows · {preview.columns.length} columns</span>}
          </label>

          {preview && (
            <>
              <div className="form-field">
                <label htmlFor="objective">Business objective</label>
                <textarea
                  id="objective"
                  value={objective}
                  onChange={(event) => setObjective(event.target.value)}
                  placeholder="What are you trying to understand or predict?"
                  rows={3}
                />
              </div>

              <div className="form-field">
                <label htmlFor="task">ML task</label>
                <select id="task" value={task} onChange={(event) => updateTask(event.target.value as Task)}>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                  <option value="forecasting">Forecasting</option>
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="target">Target column</label>
                <select
                  id="target"
                  value={target}
                  onChange={(event) => {
                    const nextTarget = event.target.value;
                    setTarget(nextTarget);
                    if (dateColumn === nextTarget) {
                      setDateColumn(targetOptions.find((column) => column !== nextTarget) ?? "");
                    }
                  }}
                >
                  {targetOptions.map((column) => <option key={column} value={column}>{column}</option>)}
                </select>
              </div>

              {task === "forecasting" ? (
                <div className="form-field">
                  <label htmlFor="date-column">Date column</label>
                  <select id="date-column" value={dateColumn} onChange={(event) => setDateColumn(event.target.value)}>
                    {featureOptions.map((column) => <option key={column} value={column}>{column}</option>)}
                  </select>
                  <p className="field-note">Requires regularly spaced, unique timestamps.</p>
                </div>
              ) : (
                <div className="form-field">
                  <label>Exclude IDs, sensitive or leaky features</label>
                  <div className="check-list">
                    {featureOptions.map((column) => (
                      <label className="check-option" key={column}>
                        <input
                          type="checkbox"
                          checked={excluded.includes(column)}
                          onChange={() => toggleExcluded(column)}
                        />
                        <span>{column}</span>
                      </label>
                    ))}
                  </div>
                </div>
              )}

              <div className="settings-grid">
                <div className="form-field">
                  <label htmlFor="folds">CV folds</label>
                  <input id="folds" type="number" min={2} max={10} value={folds}
                    onChange={(event) => setFolds(Number(event.target.value))} />
                </div>
                <div className="form-field">
                  <label htmlFor="holdout">Holdout %</label>
                  <input id="holdout" type="number" min={5} max={40} step={5} value={testSize}
                    onChange={(event) => setTestSize(Number(event.target.value))} />
                </div>
              </div>
              <div className="form-field">
                <label htmlFor="seed">Random seed</label>
                <input id="seed" type="number" min={0} max={100000} value={randomState}
                  onChange={(event) => setRandomState(Number(event.target.value))} />
              </div>

              <label className="check-option advisor-option">
                <input type="checkbox" checked={useAdvisor} onChange={(event) => setUseAdvisor(event.target.checked)} />
                <span>Enable configured LLM advisors</span>
              </label>
              <p className="field-note">
                Optional advisors need an authorized endpoint configured by the operator. They receive aggregate evidence and feature names, not raw rows.
              </p>

              <form onSubmit={runWorkflow}>
                <label className="check-option review-option">
                  <input type="checkbox" checked={reviewed} onChange={(event) => setReviewed(event.target.checked)} />
                  <span>I reviewed target and feature suitability</span>
                </label>
                <button className="primary-button" type="submit" disabled={busy !== null || !reviewed || !objective.trim()}>
                  {busy === "run" ? "Running workflow..." : "Run agent team"}
                  <span aria-hidden="true">→</span>
                </button>
              </form>
            </>
          )}
        </aside>

        <section className="main-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">02 / ANALYZE</p>
              <h2>{result ? "Workflow results" : "Data intelligence"}</h2>
            </div>
            {preview && <span className="dataset-badge">DATASET CONNECTED</span>}
          </div>

          {error && <div className="alert alert-error" role="alert">{error}</div>}
          {notice && !error && <div className="alert alert-success" role="status">{notice}</div>}

          {!preview ? (
            <div className="empty-state">
              <div className="empty-orbit" aria-hidden="true"><span>CSV</span></div>
              <h3>Start with a dataset</h3>
              <p>Upload a CSV to inspect its schema, missing values, and sample rows.</p>
              <div className="demo-links">
                <span>Try the included demo data:</span>
                <a href="https://github.com/PATILAYUSH-ux/MLTantra/blob/main/demo_customers.csv" target="_blank" rel="noreferrer">Customer churn</a>
                <a href="https://github.com/PATILAYUSH-ux/MLTantra/blob/main/demo_sales.csv" target="_blank" rel="noreferrer">Monthly sales</a>
              </div>
            </div>
          ) : (
            <>
              <div className="stat-grid">
                <article className="stat-card"><span>ROWS</span><strong>{preview.rows.toLocaleString()}</strong><small>observations</small></article>
                <article className="stat-card"><span>COLUMNS</span><strong>{preview.columns.length}</strong><small>features in schema</small></article>
                <article className="stat-card"><span>MISSING CELLS</span><strong>{preview.missing_cells.toLocaleString()}</strong><small>values to review</small></article>
                <article className="stat-card stat-card-accent"><span>ML TASK</span><strong>{task === "forecasting" ? "Forecast" : task === "classification" ? "Classify" : "Regress"}</strong><small>operator selected</small></article>
              </div>

              <nav className="panel-tabs" aria-label="Results sections">
                {([
                  ["overview", "Data preview"],
                  ["results", "Model results"],
                  ["predictions", "Predictions"],
                  ["logs", "Agent log"],
                ] as [Panel, string][]).map(([panel, label]) => (
                  <button
                    className={activePanel === panel ? "panel-tab active" : "panel-tab"}
                    key={panel}
                    onClick={() => setActivePanel(panel)}
                    type="button"
                  >
                    {label}
                    {panel === "results" && result && <span className="tab-dot" />}
                  </button>
                ))}
              </nav>

              {activePanel === "overview" && (
                <div className="content-card">
                  <div className="content-card-heading">
                    <div><h3>Dataset preview</h3><p>First 10 records from your uploaded CSV.</p></div>
                    <span className="small-chip">{preview.columns.length} fields</span>
                  </div>
                  <ResultTable rows={preview.preview} />
                  <div className="schema-list">
                    {preview.columns.map((column) => (
                      <span className="schema-chip" key={column}><b>{column}</b><i>{preview.types[column]}</i></span>
                    ))}
                  </div>
                  <p className="privacy-note">Uploaded rows are processed by this public Vercel app. Do not upload sensitive or confidential data.</p>
                </div>
              )}

              {activePanel === "results" && (
                <div className="content-card">
                  {!result ? (
                    <div className="inner-empty"><h3>No model results yet</h3><p>Describe the objective and run the workflow to compare models.</p></div>
                  ) : (
                    <>
                      <div className="champion-banner">
                        <span className="champion-mark">★</span>
                        <div><span className="card-kicker">SELECTED MODEL</span><h3>{result.best}</h3></div>
                        <span className="target-tag">Target · {result.target}</span>
                      </div>
                      <div className="metric-grid">
                        {Object.entries(result.metrics).map(([name, value]) => (
                          <article className="metric-card" key={name}>
                            <span>{name.replaceAll("_", " ")}</span>
                            <strong>{value === null ? "N/A" : Number(value).toFixed(4)}</strong>
                          </article>
                        ))}
                      </div>
                      <div className="result-section">
                        <h3>Cross-validation leaderboard</h3>
                        <p className="muted">Higher is better; regression scores use negative MAE.</p>
                        <div className="score-list">
                          {Object.entries(result.scores).sort((a, b) => b[1] - a[1]).map(([name, score], index) => (
                            <div className="score-row" key={name}>
                              <span className={index === 0 ? "rank rank-first" : "rank"}>{String(index + 1).padStart(2, "0")}</span>
                              <span className="score-name">{name}</span>
                              <div className="score-track"><span style={{ width: `${Math.min(100, Math.max(2, (score / Math.max(...Object.values(result.scores), 0.001)) * 100))}%` }} /></div>
                              <b>{score.toFixed(4)}</b>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="result-section">
                        <h3>Holdout permutation importance <span className="small-chip">not causal</span></h3>
                        <div className="importance-list">
                          {importance.map(([name, value]) => (
                            <div className="importance-row" key={name}>
                              <span>{name}</span>
                              <div className="importance-track"><span style={{ width: `${Math.max(1, (Math.abs(value) / maxImportance) * 100)}%` }} /></div>
                              <b>{value.toFixed(4)}</b>
                            </div>
                          ))}
                        </div>
                      </div>
                    </>
                  )}
                </div>
              )}

              {activePanel === "predictions" && (
                <div className="content-card">
                  {!result ? (
                    <div className="inner-empty"><h3>Predictions appear after evaluation</h3><p>Run a workflow to review holdout predictions and forecast values.</p></div>
                  ) : (
                    <>
                      <div className="result-section">
                        <h3>{result.forecast ? "Future forecast" : "Holdout predictions"}</h3>
                        <ResultTable rows={result.forecast ?? result.predictions} />
                      </div>
                      {!result.forecast && (
                        <form className="batch-form" onSubmit={runBatchPrediction}>
                          <h3>Predict new rows</h3>
                          <p className="muted">Enter a JSON array with the same input features. This re-runs training from your CSV rather than loading an untrusted model file.</p>
                          <textarea value={batchRows} onChange={(event) => setBatchRows(event.target.value)} rows={5} aria-label="Prediction rows JSON" />
                          <button className="secondary-button" type="submit" disabled={busy !== null}>
                            {busy === "predict" ? "Training and predicting..." : "Predict rows"}
                          </button>
                          {batchPredictions && (
                            <div className="prediction-output">
                              <h4>New predictions</h4>
                              <ResultTable rows={batchPredictions.map((value, index) => ({ row: index + 1, prediction: value }))} />
                            </div>
                          )}
                        </form>
                      )}
                    </>
                  )}
                </div>
              )}

              {activePanel === "logs" && (
                <div className="content-card">
                  <div className="content-card-heading">
                    <div><h3>Agent control center</h3><p>Stages are sequenced by the Python coordinator; advisors are optional.</p></div>
                    {result && <span className="small-chip">{result.logs.length} stages</span>}
                  </div>
                  {!result ? <div className="inner-empty"><p>Agent evidence will appear here after a workflow run.</p></div> : (
                    <div className="log-list">
                      {result.logs.map((entry, index) => (
                        <details className="log-entry" key={`${entry.agent}-${index}`}>
                          <summary><span className="log-number">{String(index + 1).padStart(2, "0")}</span><b>{entry.agent}</b><time>{entry.time}</time></summary>
                          <pre>{JSON.stringify(entry.evidence, null, 2)}</pre>
                          {entry.advisor && <p className="advisor-text">{entry.advisor}</p>}
                        </details>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </section>
      </section>

      <footer className="footer">
        <p>MLTantra AI <span>·</span> A bounded ML starter, not a production AutoML system.</p>
        <p>Review split suitability, leakage, fairness, and data permissions before use.</p>
      </footer>
    </main>
  );
}
