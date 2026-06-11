const DEFAULT_FEATURES = 6;
const DEFAULT_ROWS = [
  [12, 180, 36, 0, 62, 8, 0],
  [16, 210, 44, 2, 75, 10, 0],
  [20, 230, 48, 4, 82, 12, 0],
  [32, 310, 59, 8, 110, 20, 1],
  [40, 380, 65, 12, 142, 25, 1],
  [45, 410, 70, 16, 160, 29, 1],
  [24, 250, 50, 5, 90, 14, 0],
  [36, 340, 62, 10, 125, 22, 1],
  [14, 190, 38, 1, 68, 9, 0],
  [50, 450, 74, 20, 175, 34, 1]
];

const state = {
  featureCount: DEFAULT_FEATURES,
  rows: cloneRows(DEFAULT_ROWS),
  training: null
};

const els = {
  learningRate: document.getElementById("learningRate"),
  dataTable: document.getElementById("dataTable"),
  normalizedSection: document.getElementById("normalizedSection"),
  normalizedTable: document.getElementById("normalizedTable"),
  stepsSection: document.getElementById("stepsSection"),
  trainingSteps: document.getElementById("trainingSteps"),
  summarySection: document.getElementById("summarySection"),
  summaryTable: document.getElementById("summaryTable"),
  modelSection: document.getElementById("modelSection"),
  modelOutput: document.getElementById("modelOutput"),
  predictionSection: document.getElementById("predictionSection"),
  predictionInputs: document.getElementById("predictionInputs"),
  predictionResult: document.getElementById("predictionResult")
};

document.getElementById("addFeatureBtn").addEventListener("click", addFeature);
document.getElementById("addRowBtn").addEventListener("click", addRow);
document.getElementById("deleteRowBtn").addEventListener("click", deleteSelectedRows);
document.getElementById("resetBtn").addEventListener("click", resetData);
document.getElementById("startTrainingBtn").addEventListener("click", trainModel);
document.getElementById("predictBtn").addEventListener("click", predictNewData);

renderEditableTable();

function cloneRows(rows) {
  return rows.map(row => [...row]);
}

function featureNames() {
  return Array.from({ length: state.featureCount }, (_, index) => `X${index + 1}`);
}

function weightNames() {
  return Array.from({ length: state.featureCount }, (_, index) => `W${index + 1}`);
}

function formatNumber(value, digits = 6) {
  if (!Number.isFinite(value)) return "0.000000";
  const fixed = value.toFixed(digits);
  return Object.is(Number(fixed), -0) ? (0).toFixed(digits) : fixed;
}

function formatCompact(value) {
  if (!Number.isFinite(value)) return "0";
  const fixed = value.toFixed(6).replace(/\.?0+$/, "");
  return fixed === "-0" ? "0" : fixed;
}

function parseCellValue(input, fallback = 0) {
  const value = Number(input.value);
  return Number.isFinite(value) ? value : fallback;
}

function syncRowsFromTable() {
  const bodyRows = [...els.dataTable.querySelectorAll("tbody tr")];
  state.rows = bodyRows.map(row => {
    const inputs = [...row.querySelectorAll("input[type='number']")];
    return inputs.map(input => parseCellValue(input));
  });
}

function renderEditableTable() {
  const names = featureNames();
  const thead = `
    <thead>
      <tr>
        <th>選取</th>
        <th>#</th>
        ${names.map(name => `<th>${name}</th>`).join("")}
        <th>Y</th>
      </tr>
    </thead>
  `;

  const tbody = state.rows.map((row, rowIndex) => `
    <tr>
      <td><input class="row-select" type="checkbox" aria-label="選取第 ${rowIndex + 1} 筆"></td>
      <td>${rowIndex + 1}</td>
      ${row.map((value, colIndex) => `
        <td>
          <input
            type="number"
            step="any"
            value="${value}"
            aria-label="${colIndex < state.featureCount ? `第 ${rowIndex + 1} 筆 ${names[colIndex]}` : `第 ${rowIndex + 1} 筆 Y`}"
          >
        </td>
      `).join("")}
    </tr>
  `).join("");

  els.dataTable.innerHTML = `${thead}<tbody>${tbody}</tbody>`;
}

function addFeature() {
  syncRowsFromTable();
  state.featureCount += 1;
  state.rows = state.rows.map(row => {
    const y = row[row.length - 1];
    return [...row.slice(0, -1), 0, y];
  });
  clearResults();
  renderEditableTable();
}

function addRow() {
  syncRowsFromTable();
  state.rows.push([...Array(state.featureCount).fill(0), 0]);
  clearResults();
  renderEditableTable();
}

function deleteSelectedRows() {
  const selections = [...els.dataTable.querySelectorAll(".row-select")];
  syncRowsFromTable();
  const nextRows = state.rows.filter((_, index) => !selections[index].checked);
  state.rows = nextRows.length ? nextRows : [[...Array(state.featureCount).fill(0), 0]];
  clearResults();
  renderEditableTable();
}

function resetData() {
  state.featureCount = DEFAULT_FEATURES;
  state.rows = cloneRows(DEFAULT_ROWS);
  state.training = null;
  clearResults();
  renderEditableTable();
}

function clearResults() {
  state.training = null;
  [
    els.normalizedSection,
    els.stepsSection,
    els.summarySection,
    els.modelSection,
    els.predictionSection
  ].forEach(section => section.classList.add("hidden"));
  els.predictionResult.classList.add("hidden");
  els.predictionResult.innerHTML = "";
}

function getDataset() {
  syncRowsFromTable();
  return state.rows.map(row => ({
    x: row.slice(0, state.featureCount).map(Number),
    y: Number(row[state.featureCount]) || 0
  }));
}

function normalizeDataset(dataset) {
  const mins = Array(state.featureCount).fill(Infinity);
  const maxs = Array(state.featureCount).fill(-Infinity);

  dataset.forEach(sample => {
    sample.x.forEach((value, index) => {
      mins[index] = Math.min(mins[index], value);
      maxs[index] = Math.max(maxs[index], value);
    });
  });

  const normalized = dataset.map(sample => ({
    x: sample.x.map((value, index) => {
      const range = maxs[index] - mins[index];
      return range === 0 ? 0 : (value - mins[index]) / range;
    }),
    y: sample.y
  }));

  return { normalized, mins, maxs };
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function trainModel() {
  const alpha = Number(els.learningRate.value);
  if (!Number.isFinite(alpha) || alpha < 0) {
    alert("請輸入有效且不小於 0 的學習率 α。");
    return;
  }

  const dataset = getDataset();
  const normalizedInfo = normalizeDataset(dataset);
  let weights = Array(state.featureCount).fill(0);
  let bias = 0;
  const steps = [];

  normalizedInfo.normalized.forEach((sample, sampleIndex) => {
    const beforeWeights = [...weights];
    const beforeBias = bias;
    const z = sample.x.reduce((sum, x, index) => sum + beforeWeights[index] * x, beforeBias);
    const yHat = sigmoid(z);
    const err = sample.y - yHat;
    const weightUpdates = beforeWeights.map((weight, index) => ({
      index,
      before: weight,
      x: sample.x[index],
      after: weight + alpha * err * sample.x[index]
    }));
    weights = weightUpdates.map(item => item.after);
    bias = beforeBias + alpha * err;

    steps.push({
      sampleIndex,
      sample,
      beforeWeights,
      beforeBias,
      z,
      yHat,
      err,
      weightUpdates,
      afterWeights: [...weights],
      afterBias: bias
    });
  });

  state.training = {
    alpha,
    ...normalizedInfo,
    finalWeights: weights,
    finalBias: bias,
    steps
  };

  renderNormalizedTable();
  renderTrainingSteps();
  renderSummaryTable();
  renderFinalModel();
  renderPredictionInputs();
}

function renderNormalizedTable() {
  const names = featureNames();
  const rows = state.training.normalized.map((sample, index) => `
    <tr>
      <td>${index + 1}</td>
      ${sample.x.map(value => `<td>${formatNumber(value)}</td>`).join("")}
      <td>${formatCompact(sample.y)}</td>
    </tr>
  `).join("");

  els.normalizedTable.innerHTML = `
    <thead>
      <tr>
        <th>#</th>
        ${names.map(name => `<th>${name}</th>`).join("")}
        <th>Y</th>
      </tr>
    </thead>
    <tbody>${rows}</tbody>
  `;
  els.normalizedSection.classList.remove("hidden");
}

function renderTrainingSteps() {
  els.trainingSteps.innerHTML = state.training.steps.map(step => {
    const inputLines = step.sample.x
      .map((value, index) => `x${index + 1}=${formatNumber(value)}`)
      .concat(`y=${formatCompact(step.sample.y)}`)
      .join("\n");

    const currentWeights = step.beforeWeights
      .map((value, index) => `w${index + 1}=${formatNumber(value)}`)
      .concat(`b=${formatNumber(step.beforeBias)}`)
      .join("\n");

    const zTerms = step.beforeWeights
      .map((weight, index) => `(${formatCompact(weight)}×${formatCompact(step.sample.x[index])})`)
      .join("+");

    const updates = step.weightUpdates.map(item => (
      `w${item.index + 1}=${formatCompact(item.before)}+(${formatCompact(state.training.alpha)}×${formatCompact(step.err)}×${formatCompact(item.x)})\n` +
      `w${item.index + 1}=${formatNumber(item.after)}`
    )).join("\n\n");

    const afterWeights = step.afterWeights
      .map((value, index) => `w${index + 1}=${formatNumber(value)}`)
      .concat(`b=${formatNumber(step.afterBias)}`)
      .join("\n");

    return `
      <article class="step-card">
        <h3>第 ${step.sampleIndex + 1} 筆資料</h3>
        <div class="step-grid">
          ${calcBlock("輸入值", inputLines)}
          ${calcBlock("目前權重", currentWeights)}
          ${calcBlock("Z值計算", `z=${zTerms}+${formatCompact(step.beforeBias)}\nz=${formatNumber(step.z)}`)}
          ${calcBlock("Y-head值", `ŷ=1/(1+e^-${formatCompact(step.z)})\nŷ=${formatNumber(step.yHat)}`)}
          ${calcBlock("ERR值", `err=y-ŷ\nerr=${formatCompact(step.sample.y)}-${formatNumber(step.yHat)}\nerr=${formatNumber(step.err)}`)}
          ${calcBlock("學習率", `α=${formatCompact(state.training.alpha)}`)}
          ${calcBlock("權重更新", updates)}
          ${calcBlock("偏差更新", `b=${formatCompact(step.beforeBias)}+(${formatCompact(state.training.alpha)}×${formatCompact(step.err)})\nb=${formatNumber(step.afterBias)}`)}
          ${calcBlock("更新後權重與偏差", afterWeights)}
        </div>
      </article>
    `;
  }).join("");
  els.stepsSection.classList.remove("hidden");
}

function calcBlock(title, body) {
  return `
    <div class="calc-block">
      <h4>${title}</h4>
      <pre>${body}</pre>
    </div>
  `;
}

function renderSummaryTable() {
  const weights = weightNames();
  const rows = state.training.steps.map(step => `
    <tr>
      <td>${step.sampleIndex + 1}</td>
      <td>${formatNumber(step.z)}</td>
      <td>${formatNumber(step.yHat)}</td>
      <td>${formatNumber(step.err)}</td>
      <td>${formatNumber(step.afterBias)}</td>
      ${step.afterWeights.map(value => `<td>${formatNumber(value)}</td>`).join("")}
    </tr>
  `).join("");

  els.summaryTable.innerHTML = `
    <thead>
      <tr>
        <th>Sample</th>
        <th>Z</th>
        <th>Y-head</th>
        <th>ERR</th>
        <th>Bias</th>
        ${weights.map(name => `<th>${name}</th>`).join("")}
      </tr>
    </thead>
    <tbody>${rows}</tbody>
  `;
  els.summarySection.classList.remove("hidden");
}

function renderFinalModel() {
  const terms = state.training.finalWeights
    .map((weight, index) => `${formatNumber(weight)} × x${index + 1}`)
    .join(" +\n");
  els.modelOutput.textContent = `z =\n${terms} +\n${formatNumber(state.training.finalBias)}\n\nŷ = 1 / (1 + e^(-z))`;
  els.modelSection.classList.remove("hidden");
}

function renderPredictionInputs() {
  els.predictionInputs.innerHTML = featureNames().map((name, index) => `
    <label class="field-label" for="predict-${index}">
      ${name}
      <input id="predict-${index}" type="number" step="any" value="0">
    </label>
  `).join("");
  els.predictionResult.classList.add("hidden");
  els.predictionResult.innerHTML = "";
  els.predictionSection.classList.remove("hidden");
}

function predictNewData() {
  if (!state.training) return;

  const rawValues = Array.from({ length: state.featureCount }, (_, index) => {
    const input = document.getElementById(`predict-${index}`);
    return parseCellValue(input);
  });

  const normalized = rawValues.map((value, index) => {
    const range = state.training.maxs[index] - state.training.mins[index];
    return range === 0 ? 0 : (value - state.training.mins[index]) / range;
  });

  const z = normalized.reduce(
    (sum, x, index) => sum + state.training.finalWeights[index] * x,
    state.training.finalBias
  );
  const yHat = sigmoid(z);
  const isAbnormal = yHat >= 0.5;

  els.predictionResult.innerHTML = `
    <div class="calc-block">
      <h4>標準化結果</h4>
      <pre>${normalized.map((value, index) => `x${index + 1}=${formatNumber(value)}`).join("\n")}</pre>
    </div>
    <div class="calc-block" style="margin-top: 12px;">
      <h4>預測計算</h4>
      <pre>z=${formatNumber(z)}
ŷ=${formatNumber(yHat)}</pre>
      <div class="prediction-badge ${isAbnormal ? "abnormal" : "normal"}">
        預測結果：${isAbnormal ? "異常" : "正常"}
      </div>
    </div>
  `;
  els.predictionResult.classList.remove("hidden");
}
