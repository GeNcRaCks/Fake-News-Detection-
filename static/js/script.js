/* ── Fake News Detection System — Frontend Logic ── */
document.addEventListener('DOMContentLoaded', () => {
    // ── Elements ──
    const form = document.getElementById('predictForm');
    const input = document.getElementById('newsInput');
    const charCount = document.getElementById('charCount');
    const verifyBtn = document.getElementById('verifyBtn');
    const btnText = verifyBtn.querySelector('.btn-text');
    const btnLoading = verifyBtn.querySelector('.btn-loading');
    const loadingSection = document.getElementById('loadingSection');
    const errorSection = document.getElementById('errorSection');
    const resultsSection = document.getElementById('resultsSection');
    const retryBtn = document.getElementById('retryBtn');
    const themeToggle = document.getElementById('themeToggle');
    const themeIcon = document.getElementById('themeIcon');
    const historyToggle = document.getElementById('historyToggle');
    const historySidebar = document.getElementById('historySidebar');
    const historyOverlay = document.getElementById('historyOverlay');
    const closeHistory = document.getElementById('closeHistory');
    const clearHistory = document.getElementById('clearHistory');
    const historyList = document.getElementById('historyList');
    const historyBadge = document.getElementById('historyBadge');
    const copyResultBtn = document.getElementById('copyResultBtn');
    const explanationToggle = document.getElementById('explanationToggle');
    const explanationContent = document.getElementById('explanationContent');
    const explanationArrow = document.getElementById('explanationArrow');

    let lastResult = null;

    // ── Theme ──
    const savedTheme = localStorage.getItem('theme') || 'dark';
    document.documentElement.setAttribute('data-theme', savedTheme);
    updateThemeIcon(savedTheme);

    themeToggle.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme');
        const next = current === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        localStorage.setItem('theme', next);
        updateThemeIcon(next);
    });

    function updateThemeIcon(theme) {
        themeIcon.className = theme === 'dark' ? 'bi bi-moon-stars-fill' : 'bi bi-sun-fill';
    }

    // ── Char Counter ──
    input.addEventListener('input', () => {
        charCount.textContent = input.value.length;
    });

    // ── Sample Chips ──
    document.querySelectorAll('.sample-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            input.value = chip.dataset.text;
            charCount.textContent = input.value.length;
            input.focus();
            showToast('Sample loaded!', 'info');
        });
    });

    // ── Form Submit ──
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = input.value.trim();
        if (!text) { showToast('Please enter news text.', 'error'); return; }
        if (text.length < 10) { showToast('Please enter at least 10 characters.', 'error'); return; }
        await analyzeNews(text);
    });

    retryBtn.addEventListener('click', () => {
        errorSection.style.display = 'none';
        input.focus();
    });

    // ── Analyze ──
    async function analyzeNews(text) {
        setLoading(true);
        try {
            const res = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });
            const data = await res.json();
            if (!data.success) {
                showError(data.error || 'Analysis failed.');
                return;
            }
            lastResult = data;
            displayResults(data);
            saveToHistory(text, data);
        } catch (err) {
            showError('Could not connect to server. Make sure the Flask app is running.');
        } finally {
            setLoading(false);
        }
    }

    function setLoading(on) {
        verifyBtn.disabled = on;
        btnText.style.display = on ? 'none' : 'flex';
        btnLoading.style.display = on ? 'flex' : 'none';
        loadingSection.style.display = on ? 'block' : 'none';
        if (on) { resultsSection.style.display = 'none'; errorSection.style.display = 'none'; }
    }

    function showError(msg) {
        loadingSection.style.display = 'none';
        resultsSection.style.display = 'none';
        errorSection.style.display = 'block';
        document.getElementById('errorMessage').textContent = msg;
        errorSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    // ── Display Results ──
    function displayResults(data) {
        errorSection.style.display = 'none';
        resultsSection.style.display = 'block';

        const isReal = data.prediction === 'REAL';
        const color = isReal ? 'real' : 'fake';

        // Verdict badge
        const badge = document.getElementById('verdictBadge');
        badge.className = 'verdict-badge ' + color;
        document.getElementById('verdictIcon').textContent = isReal ? '✅' : '❌';
        document.getElementById('verdictText').textContent = data.prediction;

        // Gauge animation
        animateGauge(data.confidence, isReal);

        // Probability bars
        document.getElementById('realProbValue').textContent = data.real_probability + '%';
        document.getElementById('fakeProbValue').textContent = data.fake_probability + '%';
        setTimeout(() => {
            document.getElementById('realProbBar').style.width = data.real_probability + '%';
            document.getElementById('fakeProbBar').style.width = data.fake_probability + '%';
        }, 200);

        // Credibility
        const cred = data.explanation;
        const credBadge = document.getElementById('credibilityBadge');
        credBadge.textContent = cred.credibility_label;
        credBadge.className = 'credibility-badge ' + cred.credibility_label.toLowerCase();
        document.getElementById('credibilityValue').textContent = cred.credibility_score + '/100';
        setTimeout(() => {
            const fill = document.getElementById('credibilityBarFill');
            fill.style.width = cred.credibility_score + '%';
            if (cred.credibility_score >= 70) fill.style.background = 'var(--real)';
            else if (cred.credibility_score >= 45) fill.style.background = '#ffc107';
            else fill.style.background = 'var(--fake)';
        }, 300);

        // Readability
        document.getElementById('readabilityScore').textContent = cred.readability.score;
        document.getElementById('readabilityLabel').textContent = cred.readability.label;
        document.getElementById('readabilityDesc').textContent = cred.readability.description;

        // Word chips
        renderWordChips('realWordChips', cred.top_real_words, 'real-word');
        renderWordChips('fakeWordChips', cred.top_fake_words, 'fake-word');

        // Flags
        const flagsSection = document.getElementById('flagsSection');
        const flagsList = document.getElementById('flagsList');
        if (cred.flags && cred.flags.length > 0) {
            flagsSection.style.display = 'block';
            flagsList.innerHTML = cred.flags.map(f =>
                `<div class="flag-item"><i class="bi bi-exclamation-triangle-fill"></i> ${escapeHtml(f)}</div>`
            ).join('');
        } else {
            flagsSection.style.display = 'none';
        }

        // Articles
        renderArticles(data);

        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    function animateGauge(percent, isReal) {
        const fill = document.getElementById('gaugeFill');
        const text = document.getElementById('gaugePercent');
        const circumference = 2 * Math.PI * 85; // r=85
        const offset = circumference - (percent / 100) * circumference;
        fill.style.stroke = isReal ? 'var(--real)' : 'var(--fake)';
        fill.style.strokeDasharray = circumference;
        // Reset then animate
        fill.style.transition = 'none';
        fill.style.strokeDashoffset = circumference;
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                fill.style.transition = 'stroke-dashoffset 1.5s cubic-bezier(.4,0,.2,1)';
                fill.style.strokeDashoffset = offset;
            });
        });
        // Animate number
        animateNumber(text, 0, percent, 1200);
    }

    function animateNumber(el, from, to, duration) {
        const start = performance.now();
        function step(now) {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const val = from + (to - from) * eased;
            el.textContent = Math.round(val) + '%';
            if (progress < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
    }

    function renderWordChips(containerId, words, cls) {
        const container = document.getElementById(containerId);
        if (!words || words.length === 0) {
            container.innerHTML = '<span class="no-data">No significant features</span>';
            return;
        }
        container.innerHTML = words.map(([word, weight]) =>
            `<span class="word-chip ${cls}">${escapeHtml(word)}</span>`
        ).join('');
    }

    function renderArticles(data) {
        const grid = document.getElementById('articlesGrid');
        const noArticles = document.getElementById('noArticles');
        const errDiv = document.getElementById('articlesError');
        const errText = document.getElementById('articlesErrorText');

        document.getElementById('articlesCount').textContent = data.articles_count + ' articles found';
        document.getElementById('trustedCount').textContent = data.trusted_articles_count + ' from trusted sources';

        if (data.articles_error) {
            errDiv.style.display = 'flex';
            errText.textContent = data.articles_error;
        } else {
            errDiv.style.display = 'none';
        }

        // Clear old articles (keep noArticles div)
        grid.querySelectorAll('.article-card').forEach(el => el.remove());

        if (!data.articles || data.articles.length === 0) {
            noArticles.style.display = 'block';
            return;
        }
        noArticles.style.display = 'none';

        data.articles.forEach(article => {
            const card = document.createElement('a');
            card.className = 'article-card';
            card.href = article.url;
            card.target = '_blank';
            card.rel = 'noopener noreferrer';

            const thumbHtml = article.image_url
                ? `<img class="article-thumb" src="${escapeHtml(article.image_url)}" alt="" loading="lazy" onerror="this.style.display='none'">`
                : '';

            const trustedClass = article.is_trusted ? 'trusted' : '';
            const trustedIcon = article.is_trusted ? '<i class="bi bi-patch-check-fill"></i> ' : '';

            card.innerHTML = `
                ${thumbHtml}
                <div class="article-info">
                    <span class="article-source ${trustedClass}">${trustedIcon}${escapeHtml(article.source)}</span>
                    <div class="article-title">${escapeHtml(article.title)}</div>
                    <div class="article-desc">${escapeHtml(article.description || '')}</div>
                </div>
            `;
            grid.appendChild(card);
        });
    }

    // ── Explanation Toggle ──
    explanationToggle.addEventListener('click', () => {
        const open = explanationContent.style.maxHeight;
        if (!open || open === '0px') {
            explanationContent.style.maxHeight = explanationContent.scrollHeight + 'px';
            explanationArrow.classList.add('rotated');
        } else {
            explanationContent.style.maxHeight = '0px';
            explanationArrow.classList.remove('rotated');
        }
    });
    // Start open
    explanationContent.style.maxHeight = 'none';

    // ── Copy Result ──
    copyResultBtn.addEventListener('click', () => {
        if (!lastResult) return;
        const text = `VerifyAI Result:\nPrediction: ${lastResult.prediction}\nConfidence: ${lastResult.confidence}%\nCredibility: ${lastResult.explanation.credibility_label} (${lastResult.explanation.credibility_score}/100)`;
        navigator.clipboard.writeText(text).then(() => showToast('Copied!', 'success'));
    });

    // ── History ──
    function getHistory() { return JSON.parse(localStorage.getItem('searchHistory') || '[]'); }
    function setHistory(h) { localStorage.setItem('searchHistory', JSON.stringify(h)); }

    function saveToHistory(text, data) {
        const history = getHistory();
        history.unshift({
            text: text.substring(0, 200),
            prediction: data.prediction,
            confidence: data.confidence,
            timestamp: new Date().toISOString()
        });
        if (history.length > 50) history.pop();
        setHistory(history);
        renderHistory();
    }

    function renderHistory() {
        const history = getHistory();
        historyBadge.textContent = history.length;
        const empty = document.getElementById('historyEmpty');
        if (history.length === 0) { empty.style.display = 'block'; return; }
        empty.style.display = 'none';
        // Remove old items
        historyList.querySelectorAll('.history-item').forEach(el => el.remove());
        history.forEach((item, i) => {
            const div = document.createElement('div');
            div.className = 'history-item';
            const d = new Date(item.timestamp);
            const time = d.toLocaleDateString() + ' ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            const cls = item.prediction === 'REAL' ? 'real' : 'fake';
            div.innerHTML = `
                <div class="h-text">${escapeHtml(item.text)}</div>
                <div class="h-meta">
                    <span>${time}</span>
                    <span class="h-verdict ${cls}">${item.prediction} ${item.confidence}%</span>
                </div>
            `;
            div.addEventListener('click', () => {
                input.value = item.text;
                charCount.textContent = item.text.length;
                closeSidebar();
                input.focus();
            });
            historyList.appendChild(div);
        });
    }

    historyToggle.addEventListener('click', () => { historySidebar.classList.add('open'); historyOverlay.classList.add('show'); });
    closeHistory.addEventListener('click', closeSidebar);
    historyOverlay.addEventListener('click', closeSidebar);
    function closeSidebar() { historySidebar.classList.remove('open'); historyOverlay.classList.remove('show'); }
    clearHistory.addEventListener('click', () => { setHistory([]); renderHistory(); showToast('History cleared', 'info'); });
    renderHistory();

    // ── Toast ──
    function showToast(msg, type = 'info') {
        const container = document.getElementById('toastContainer');
        const toast = document.createElement('div');
        toast.className = 'toast ' + type;
        toast.innerHTML = `<i class="bi bi-${type === 'success' ? 'check-circle' : type === 'error' ? 'x-circle' : 'info-circle'}"></i> ${escapeHtml(msg)}`;
        container.appendChild(toast);
        setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 3000);
    }

    // ── Particles ──
    const canvas = document.getElementById('particleCanvas');
    const ctx = canvas.getContext('2d');
    let particles = [];
    function resizeCanvas() { canvas.width = window.innerWidth; canvas.height = window.innerHeight; }
    window.addEventListener('resize', resizeCanvas);
    resizeCanvas();

    for (let i = 0; i < 60; i++) {
        particles.push({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            r: Math.random() * 2 + 0.5,
            dx: (Math.random() - 0.5) * 0.5,
            dy: (Math.random() - 0.5) * 0.5,
            o: Math.random() * 0.3 + 0.1
        });
    }

    function drawParticles() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        particles.forEach(p => {
            p.x += p.dx; p.y += p.dy;
            if (p.x < 0 || p.x > canvas.width) p.dx *= -1;
            if (p.y < 0 || p.y > canvas.height) p.dy *= -1;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = isDark ? `rgba(108,99,255,${p.o})` : `rgba(108,99,255,${p.o * 0.5})`;
            ctx.fill();
        });
        // Draw connections
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 120) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    const alpha = (1 - dist / 120) * 0.08;
                    ctx.strokeStyle = isDark ? `rgba(108,99,255,${alpha})` : `rgba(108,99,255,${alpha * 0.5})`;
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(drawParticles);
    }
    drawParticles();

    function escapeHtml(str) {
        if (!str) return '';
        return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }
});
