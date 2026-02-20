let selectedFile = null;
let downloadFilename = null;

function showTab(tabName) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-button').forEach(b => b.classList.remove('active'));
    document.getElementById(tabName + '-tab').classList.add('active');
    event.target.classList.add('active');
}

async function analyzeText() {
    const text = document.getElementById('text-input').value.trim();
    if (!text) { alert('Masukkan teks terlebih dahulu'); return; }
    
    showLoading(true);
    try {
        const response = await fetch('/analyze_text', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({text})
        });
        const data = await response.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        displayTextResult(data);
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        showLoading(false);
    }
}

function displayTextResult(data) {
    document.getElementById('result-original').textContent = data.original_text;
    document.getElementById('result-processed').textContent = data.processed_text;
    const sentimentEl = document.getElementById('result-sentiment');
    
    // Add emoji icon based on sentiment
    const sentimentIcon = data.label.toLowerCase() === 'positif' ? '😊 ' : '😞 ';
    sentimentEl.textContent = sentimentIcon + data.label;
    sentimentEl.className = 'value sentiment-label ' + data.label.toLowerCase();
    document.getElementById('result-confidence').textContent = (data.confidence * 100).toFixed(2) + '%';
    
    const probBars = document.getElementById('probability-bars');
    probBars.innerHTML = '';
    // Only show the predicted sentiment probability
    const predictedLabel = data.label;
    const predictedScore = data.all_scores[predictedLabel];
    const icon = predictedLabel.toLowerCase() === 'positif' ? '😊' : '😞';
    probBars.innerHTML = `<div class="probability-bar"><div class="probability-label"><span>${icon} ${predictedLabel}</span><span>${(predictedScore * 100).toFixed(2)}%</span></div><div class="probability-fill-container"><div class="probability-fill" style="width: ${predictedScore * 100}%"></div></div></div>`;
    
    // Add fade-in animation
    const resultContainer = document.getElementById('text-result');
    resultContainer.style.display = 'block';
    resultContainer.classList.remove('fade-in');
    void resultContainer.offsetWidth; // Trigger reflow
    resultContainer.classList.add('fade-in');
    
    // Smooth scroll to results
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function handleFileSelect(event) {
    selectedFile = event.target.files[0];
    if (selectedFile) {
        document.getElementById('file-name').textContent = selectedFile.name;
        uploadCSV();
    }
}

async function uploadCSV() {
    const formData = new FormData();
    formData.append('file', selectedFile);
    showLoading(true);
    try {
        const response = await fetch('/analyze_csv', { method: 'POST', body: formData });
        const data = await response.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        const select = document.getElementById('column-select');
        select.innerHTML = '<option value="">-- Pilih Kolom --</option>';
        data.columns.forEach(col => { select.innerHTML += `<option value="${col}">${col}</option>`; });
        document.getElementById('column-selection').style.display = 'block';
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        showLoading(false);
    }
}

async function processCSV() {
    const column = document.getElementById('column-select').value;
    if (!column) { alert('Pilih kolom terlebih dahulu'); return; }
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('column', column);
    showLoading(true);
    try {
        const response = await fetch('/process_csv', { method: 'POST', body: formData });
        const data = await response.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        downloadFilename = data.download_filename;
        displayCSVResults(data);
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        showLoading(false);
    }
}

function displayCSVResults(data) {
    document.getElementById('summary-total').textContent = data.summary.total;
    document.getElementById('summary-p').textContent = '😊 ' + data.summary.positif;
    document.getElementById('summary-neg').textContent = '😞 ' + data.summary.negatif;
    const tbody = document.getElementById('results-tbody');
    tbody.innerHTML = '';
    data.results.forEach(row => {
        const icon = row.sentiment.toLowerCase() === 'positif' ? '😊' : '😞';
        tbody.innerHTML += `<tr><td>${row.index}</td><td>${row.original_text.substring(0, 100)}...</td><td>${row.processed_text.substring(0, 100)}...</td><td><span class="sentiment-label ${row.sentiment.toLowerCase()}">${icon} ${row.sentiment}</span></td><td>${row.confidence}</td></tr>`;
    });
    
    // Add fade-in animation
    const resultContainer = document.getElementById('csv-result');
    resultContainer.style.display = 'block';
    resultContainer.classList.remove('fade-in');
    void resultContainer.offsetWidth; // Trigger reflow
    resultContainer.classList.add('fade-in');
    
    // Smooth scroll to results
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function downloadResults() {
    if (downloadFilename) window.location.href = '/download/' + downloadFilename;
}

function showLoading(show) {
    document.getElementById('loading-overlay').style.display = show ? 'flex' : 'none';
}