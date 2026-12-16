// Global Chart instances manager to prevent re-initialization memory leaks
const chartStore = {};

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initUploadHandler();
    initPredictionHandler();
    initTableSearch();
    
    // Initial fetch of dataset dashboard & analytics
    loadDashboardData();
    loadAnalysisData();
    loadPerformanceData();
    loadFeatureImportanceData();
});

// ====================================================
// 1. NAVIGATION & LAYOUT HANDLERS
// ====================================================
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    const sections = document.querySelectorAll('.view-section');
    const sidebar = document.getElementById('sidebar');
    const sidebarOpen = document.getElementById('sidebarOpen');
    const sidebarClose = document.getElementById('sidebarClose');

    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const targetId = item.getAttribute('data-target');

            navItems.forEach(n => n.classList.remove('active'));
            sections.forEach(s => s.classList.remove('active'));

            item.classList.add('active');
            const targetSection = document.getElementById(targetId);
            if (targetSection) {
                targetSection.classList.add('active');
            }

            // Close mobile sidebar on navigation
            if (window.innerWidth <= 768 && sidebar) {
                sidebar.classList.remove('open');
            }
        });
    });

    if (sidebarOpen) {
        sidebarOpen.addEventListener('click', () => sidebar.classList.add('open'));
    }
    if (sidebarClose) {
        sidebarClose.addEventListener('click', () => sidebar.classList.remove('open'));
    }
}

// Notification Banner Helper
function showAlert(message, type = 'danger') {
    const banner = document.getElementById('alertBanner');
    if (!banner) return;

    banner.className = `alert-banner ${type}`;
    banner.innerHTML = `<i class="fa-solid ${type === 'success' ? 'fa-circle-check' : 'fa-triangle-exclamation'}"></i> ${message}`;
    banner.classList.remove('hidden');

    setTimeout(() => {
        banner.classList.add('hidden');
    }, 8000);
}

// ====================================================
// 2. DASHBOARD DATA & TABLE PREVIEW
// ====================================================
async function loadDashboardData() {
    try {
        const response = await fetch('/api/dashboard-data');
        const data = await response.json();

        if (data.error) {
            showAlert(data.error, 'danger');
            return;
        }

        const info = data.info;
        document.getElementById('statTotalPatients').innerText = info.total_patients.toLocaleString();
        document.getElementById('statTotalFeatures').innerText = info.num_features;
        document.getElementById('statChdCases').innerText = info.chd_cases.toLocaleString();
        document.getElementById('statNonChdCases').innerText = info.non_chd_cases.toLocaleString();

        // Populate Missing Values Summary Table if element exists
        const missingTbody = document.querySelector('#missingTable tbody');
        if (missingTbody) {
            missingTbody.innerHTML = '';
            const missingSummary = info.missing_summary || {};
            
            let hasMissing = false;
            for (const [col, count] of Object.entries(missingSummary)) {
                if (count > 0) {
                    hasMissing = true;
                    const row = document.createElement('tr');
                    row.innerHTML = `
                        <td><strong>${col}</strong></td>
                        <td class="text-danger"><strong>${count}</strong></td>
                        <td><span class="badge badge-info">Imputed</span></td>
                    `;
                    missingTbody.appendChild(row);
                }
            }

            if (!hasMissing) {
                missingTbody.innerHTML = '<tr><td colspan="3" class="text-success text-center"><i class="fa-solid fa-circle-check"></i> No missing values detected in dataset.</td></tr>';
            }
        }

        // Populate Data Preview Table
        renderPreviewTable(data.preview || []);

    } catch (err) {
        console.error('Failed to load dashboard data:', err);
    }
}

function renderPreviewTable(rows) {
    const thead = document.getElementById('previewThead');
    const tbody = document.getElementById('previewTbody');

    if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td class="text-center">No data records available.</td></tr>';
        return;
    }

    const cols = Object.keys(rows[0]);
    thead.innerHTML = '<tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr>';

    tbody.innerHTML = rows.map(r => {
        return '<tr>' + cols.map(c => `<td>${r[c]}</td>`).join('') + '</tr>';
    }).join('');
}

function initTableSearch() {
    const searchInput = document.getElementById('tableSearchInput');
    if (!searchInput) return;

    searchInput.addEventListener('input', function() {
        const term = this.value.toLowerCase();
        const rows = document.querySelectorAll('#previewTbody tr');

        rows.forEach(row => {
            const text = row.innerText.toLowerCase();
            row.style.display = text.includes(term) ? '' : 'none';
        });
    });
}

// ====================================================
// 3. CSV UPLOAD HANDLER
// ====================================================
function initUploadHandler() {
    const uploadForm = document.getElementById('uploadForm');
    const fileInput = document.getElementById('csvFileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const uploadStatus = document.getElementById('uploadStatus');

    if (!uploadForm) return;

    uploadForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (!fileInput.files || fileInput.files.length === 0) {
            showAlert('Please select a Framingham CSV file to upload.', 'danger');
            return;
        }

        const file = fileInput.files[0];
        const formData = new FormData();
        formData.append('file', file);

        uploadBtn.disabled = true;
        uploadBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Validating & Training Model...';
        uploadStatus.innerText = '';

        try {
            const response = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (response.ok && result.success) {
                showAlert(result.message, 'success');
                uploadStatus.innerHTML = `<span class="text-success"><i class="fa-solid fa-circle-check"></i> ${result.message}</span>`;
                
                // Refresh all views dynamically
                await loadDashboardData();
                await loadAnalysisData();
                await loadPerformanceData();
                await loadFeatureImportanceData();
            } else {
                const errorMsg = result.error || 'Failed to upload dataset.';
                showAlert(errorMsg, 'danger');
                uploadStatus.innerHTML = `<span class="text-danger"><i class="fa-solid fa-circle-xmark"></i> ${errorMsg}</span>`;
            }
        } catch (err) {
            showAlert('Network error occurred while uploading file.', 'danger');
            uploadStatus.innerHTML = `<span class="text-danger">Upload error. Please try again.</span>`;
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.innerHTML = '<i class="fa-solid fa-upload"></i> Choose & Process CSV';
        }
    });
}

// ====================================================
// 4. DATA ANALYSIS & CHARTS
// ====================================================
async function loadAnalysisData() {
    try {
        const response = await fetch('/api/analysis-data');
        const data = await response.json();

        if (data.error) return;

        const dists = data.distributions;

        // Render Distribution Charts
        renderHistogram('chartAge', dists.age, 'Age (Years)', '#2563eb');
        renderDoughnut('chartGender', ['Female', 'Male'], [dists.gender[0] || 0, dists.gender[1] || 0], ['#ec4899', '#3b82f6']);
        renderDoughnut('chartSmoking', ['Non-Smoker', 'Smoker'], [dists.currentSmoker[0] || 0, dists.currentSmoker[1] || 0], ['#64748b', '#ef4444']);
        renderDoughnut('chartDiabetes', ['No Diabetes', 'Diabetes'], [dists.diabetes[0] || 0, dists.diabetes[1] || 0], ['#10b981', '#f59e0b']);
        renderDoughnut('chartChd', ['No 10-Yr CHD', '10-Yr CHD Event'], [dists.TenYearCHD[0] || 0, dists.TenYearCHD[1] || 0], ['#3b82f6', '#dc2626']);
        
        renderHistogram('chartCholesterol', dists.totChol, 'Total Cholesterol', '#0d9488');
        renderHistogram('chartSysBP', dists.sysBP, 'Systolic BP', '#8b5cf6');
        renderHistogram('chartBMI', dists.BMI, 'BMI', '#f59e0b');
        renderHistogram('chartHeartRate', dists.heartRate, 'Heart Rate', '#14b8a6');
        renderHistogram('chartGlucose', dists.glucose, 'Glucose', '#6366f1');

        // Render Heatmap Matrix
        renderCorrelationHeatmap(data.correlation);

    } catch (err) {
        console.error('Error loading analysis charts:', err);
    }
}

function renderHistogram(canvasId, values, label, color) {
    const ctx = document.getElementById(canvasId);
    if (!ctx || !values || values.length === 0) return;

    if (chartStore[canvasId]) chartStore[canvasId].destroy();

    // Create histogram bins
    const binsCount = 10;
    const min = Math.min(...values);
    const max = Math.max(...values);
    const step = (max - min) / binsCount;

    const binLabels = [];
    const binCounts = new Array(binsCount).fill(0);

    for (let i = 0; i < binsCount; i++) {
        const start = (min + i * step).toFixed(0);
        const end = (min + (i + 1) * step).toFixed(0);
        binLabels.push(`${start}-${end}`);
    }

    values.forEach(v => {
        let binIndex = Math.floor((v - min) / step);
        if (binIndex >= binsCount) binIndex = binsCount - 1;
        if (binIndex >= 0) binCounts[binIndex]++;
    });

    chartStore[canvasId] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: binLabels,
            datasets: [{
                label: label,
                data: binCounts,
                backgroundColor: color,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { display: false } },
                y: { beginAtZero: true, grid: { color: '#f1f5f9' } }
            }
        }
    });
}

function renderDoughnut(canvasId, labels, data, colors) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    if (chartStore[canvasId]) chartStore[canvasId].destroy();

    chartStore[canvasId] = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom' }
            }
        }
    });
}

function renderCorrelationHeatmap(corrData) {
    const container = document.getElementById('correlationHeatmap');
    if (!container || !corrData) return;

    const cols = Object.keys(corrData);
    let html = '<table class="heatmap-table"><thead><tr><th></th>';

    cols.forEach(c => html += `<th>${c}</th>`);
    html += '</tr></thead><tbody>';

    cols.forEach(rowKey => {
        html += `<tr><th>${rowKey}</th>`;
        cols.forEach(colKey => {
            const val = corrData[rowKey][colKey];
            // Compute color intensity based on correlation (-1 to 1)
            let alpha = Math.abs(val);
            let color = val >= 0 ? `rgba(37, 99, 235, ${alpha})` : `rgba(220, 38, 38, ${alpha})`;
            let textColor = alpha > 0.4 ? '#ffffff' : '#1e293b';

            html += `<td style="background-color: ${color}; color: ${textColor};" title="${rowKey} vs ${colKey}: ${val}">${val}</td>`;
        });
        html += '</tr>';
    });

    html += '</tbody></table>';
    container.innerHTML = html;
}

// ====================================================
// 5. MODEL PERFORMANCE & ROC CURVE
// ====================================================
async function loadPerformanceData() {
    try {
        const response = await fetch('/api/model-performance');
        const data = await response.json();

        if (data.error) return;

        const m = data.metrics;
        document.getElementById('metricAccuracy').innerText = (m.accuracy * 100).toFixed(1) + '%';
        document.getElementById('metricBalancedAccuracy').innerText = (m.balanced_accuracy * 100).toFixed(1) + '%';
        document.getElementById('metricPrecision').innerText = (m.precision * 100).toFixed(1) + '%';
        document.getElementById('metricRecall').innerText = (m.recall * 100).toFixed(1) + '%';
        document.getElementById('metricF1').innerText = (m.f1_score * 100).toFixed(1) + '%';
        document.getElementById('metricRocAuc').innerText = m.roc_auc.toFixed(3);
        document.getElementById('metricBrier').innerText = m.brier_score.toFixed(3);
        document.getElementById('calibrationSummary').innerText =
            `Held-out event rate: ${(m.test_event_rate * 100).toFixed(1)}%; mean predicted risk: ${(m.mean_predicted_risk * 100).toFixed(1)}%.`;
        document.getElementById('rocBadge').innerText = `ROC-AUC: ${m.roc_auc.toFixed(3)}`;

        // Confusion Matrix values
        const cm = data.confusion_matrix;
        document.getElementById('cmTN').innerText = cm.tn.toLocaleString();
        document.getElementById('cmFP').innerText = cm.fp.toLocaleString();
        document.getElementById('cmFN').innerText = cm.fn.toLocaleString();
        document.getElementById('cmTP').innerText = cm.tp.toLocaleString();

        // ROC Curve Plot
        renderRocCurve(data.roc_curve);

    } catch (err) {
        console.error('Error loading model performance:', err);
    }
}

function renderRocCurve(rocData) {
    const ctx = document.getElementById('chartRocCurve');
    if (!ctx || !rocData) return;

    if (chartStore['rocCurve']) chartStore['rocCurve'].destroy();

    const fpr = rocData.fpr;
    const tpr = rocData.tpr;

    const points = fpr.map((x, i) => ({ x: x, y: tpr[i] }));

    chartStore['rocCurve'] = new Chart(ctx, {
        type: 'line',
        data: {
            datasets: [
                {
                    label: `ROC Curve (AUC = ${rocData.auc})`,
                    data: points,
                    borderColor: '#2563eb',
                    backgroundColor: 'rgba(37, 99, 235, 0.1)',
                    fill: true,
                    tension: 0.2,
                    pointRadius: 2
                },
                {
                    label: 'Random Guess',
                    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                    borderColor: '#94a3b8',
                    borderDash: [5, 5],
                    fill: false,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    type: 'linear',
                    title: { display: true, text: 'False Positive Rate (1 - Specificity)' },
                    min: 0,
                    max: 1
                },
                y: {
                    title: { display: true, text: 'True Positive Rate (Sensitivity / Recall)' },
                    min: 0,
                    max: 1
                }
            }
        }
    });
}

// ====================================================
// 6. FEATURE IMPORTANCE CHART
// ====================================================
async function loadFeatureImportanceData() {
    try {
        const response = await fetch('/api/feature-importance');
        const data = await response.json();

        if (data.error) return;

        const importances = data.feature_importances;
        // Sort descending (which is already done by backend)
        const labels = importances.map(i => i.feature);
        const values = importances.map(i => i.importance);

        const ctx = document.getElementById('chartFeatureImportance');
        if (!ctx) return;

        if (chartStore['featImp']) chartStore['featImp'].destroy();

        chartStore['featImp'] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Feature Importance Score',
                    data: values,
                    backgroundColor: '#0d9488',
                    borderRadius: 4
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { beginAtZero: true, grid: { color: '#f1f5f9' } },
                    y: { grid: { display: false } }
                }
            }
        });

    } catch (err) {
        console.error('Error loading feature importance:', err);
    }
}

// ====================================================
// 7. PATIENT RISK PREDICTION FORM
// ====================================================
function initPredictionHandler() {
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const resultPlaceholder = document.getElementById('resultPlaceholder');
    const resultDisplay = document.getElementById('resultDisplay');
    const smokerSelect = document.getElementById('currentSmoker');
    const cigsInput = document.getElementById('cigsPerDay');

    if (!form) return;

    // Synchronize smoking status with cigarettes per day
    if (smokerSelect && cigsInput) {
        const updateSmokingState = () => {
            if (smokerSelect.value === '0') {
                cigsInput.value = '0';
                cigsInput.disabled = true;
            } else {
                cigsInput.disabled = false;
                if (!cigsInput.value || parseFloat(cigsInput.value) <= 0) {
                    cigsInput.value = '10';
                }
            }
        };

        smokerSelect.addEventListener('change', updateSmokingState);
        updateSmokingState();
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => {
            payload[key] = parseFloat(value);
        });

        // Ensure non-smoker has 0 cigarettes
        if (payload['currentSmoker'] === 0) {
            payload['cigsPerDay'] = 0;
        } else if (payload['currentSmoker'] === 1 && (!payload['cigsPerDay'] || payload['cigsPerDay'] <= 0)) {
            payload['cigsPerDay'] = 10;
        }

        predictBtn.disabled = true;
        predictBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Calculating Risk...';

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (response.ok && data.success) {
                resultPlaceholder.classList.add('hidden');
                resultDisplay.classList.remove('hidden');

                document.getElementById('resultPercentage').innerText = data.percentage;

                const badge = document.getElementById('riskBadge');
                badge.className = `risk-badge ${data.risk_color}`;
                badge.innerText = data.risk_level;

            } else {
                showAlert(data.error || 'Prediction calculation failed.', 'danger');
            }

        } catch (err) {
            showAlert('Network error occurred during risk assessment.', 'danger');
        } finally {
            predictBtn.disabled = false;
            predictBtn.innerHTML = '<i class="fa-solid fa-calculator"></i> Analyze Risk';
        }
    });
}
