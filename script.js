document.addEventListener('DOMContentLoaded', () => {
    let currentSessionId = null;

    // Interactive UI: Sidebar Toggle
    const sidebar = document.querySelector('.sidebar');
    const menuBtn = document.getElementById('menu-btn');
    const historySidebar = document.querySelector('.history-sidebar');
    const historyBtn = document.getElementById('history-btn');

    menuBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        sidebar.classList.toggle('open');
        historySidebar.classList.remove('open');
    });

    historyBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        historySidebar.classList.toggle('open');
        sidebar.classList.remove('open');
        if (historySidebar.classList.contains('open')) {
            loadSessions();
        }
    });

    document.addEventListener('click', (e) => {
        if (sidebar.classList.contains('open') && !sidebar.contains(e.target) && e.target !== menuBtn) {
            sidebar.classList.remove('open');
        }
        if (historySidebar.classList.contains('open') && !historySidebar.contains(e.target) && e.target !== historyBtn) {
            historySidebar.classList.remove('open');
        }
    });

    // Config values
    const topKSlider = document.getElementById('top_k');
    const topKVal = document.getElementById('top_k_val');
    const tempSlider = document.getElementById('temperature');
    const tempVal = document.getElementById('temperature_val');
    
    topKSlider.addEventListener('input', (e) => topKVal.textContent = e.target.value);
    tempSlider.addEventListener('input', (e) => tempVal.textContent = e.target.value);

    // Tab Navigation
    const tabs = document.querySelectorAll('.tab-btn');
    const panes = document.querySelectorAll('.tab-pane');

    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            panes.forEach(p => p.classList.remove('active'));
            
            tab.classList.add('active');
            document.getElementById(tab.dataset.tab).classList.add('active');

            if(tab.dataset.tab === 'reference' && document.getElementById('reference-list').innerHTML.includes('Loading')) {
                loadReference();
            }
        });
    });

    // Load initial config
    fetch('/api/config')
        .then(r => r.json())
        .then(data => {
            document.getElementById('lbl_llm').textContent = data.llm_model;
            document.getElementById('lbl_embed').textContent = data.embedding_model;
            document.getElementById('lbl_vs').textContent = data.vector_store;
            document.getElementById('lbl_score').textContent = data.min_relevance_score;
        })
        .catch(e => console.error("Error loading config:", e));

    // Reindex
    document.getElementById('btn-reindex').addEventListener('click', async () => {
        const btn = document.getElementById('btn-reindex');
        const origText = btn.textContent;
        btn.textContent = '🔄 Re-indexing...';
        btn.disabled = true;
        try {
            await fetch('/api/reindex', { method: 'POST' });
            alert("Cache cleared & Vector database re-indexed!");
        } catch(e) {
            alert("Error re-indexing database.");
        } finally {
            btn.textContent = origText;
            btn.disabled = false;
        }
    });

    // Chat Logic
    const chatForm = document.getElementById('chat-form');
    const queryInput = document.getElementById('query-input');
    const chatContainer = document.getElementById('chat-history-container');
    const btnDecode = document.getElementById('btn-decode');

    function scrollToBottom(el) {
        el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    }

    function addMessage(content, type = 'user', isHtml = false) {
        // Remove welcome presets if present
        const presets = chatContainer.querySelector('.presets');
        if (presets && chatContainer.children.length === 1) {
            chatContainer.innerHTML = '';
        }

        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${type}-message`;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        if (isHtml) {
            contentDiv.innerHTML = content;
        } else {
            contentDiv.textContent = content;
        }

        msgDiv.appendChild(contentDiv);
        chatContainer.appendChild(msgDiv);
        scrollToBottom(chatContainer);
        return contentDiv;
    }

    function addTypingIndicator() {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ai-message typing-msg`;
        msgDiv.innerHTML = `
            <div class="message-content">
                <div class="typing-indicator">
                    <span></span><span></span><span></span>
                </div>
            </div>
        `;
        chatContainer.appendChild(msgDiv);
        scrollToBottom(chatContainer);
        return msgDiv;
    }

    async function ensureSession(title) {
        if (!currentSessionId) {
            const res = await fetch('/api/sessions', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title: title.substring(0, 30) + (title.length > 30 ? '...' : '') })
            });
            const data = await res.json();
            currentSessionId = data.id;
        }
        return currentSessionId;
    }

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = queryInput.value.trim();
        if (!query) return;

        addMessage(query, 'user');
        queryInput.value = '';
        
        const typingEl = addTypingIndicator();
        btnDecode.disabled = true;

        try {
            await ensureSession(query);

            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: query,
                    top_k: parseInt(topKSlider.value),
                    temperature: parseFloat(tempSlider.value),
                    session_id: currentSessionId
                })
            });

            const data = await res.json();
            typingEl.remove();

            if (res.ok) {
                let html = '';
                if (!data.response) {
                    html = `<p style="color: #eab308;"><strong>⚠️ Insufficient Context:</strong> I do not have sufficient context in my knowledge base to evaluate this.</p>`;
                } else {
                    html = marked.parse(data.response);
                }

                if (data.docs && data.docs.length > 0) {
                    html += `<div class="expander"><div class="expander-header" onclick="this.nextElementSibling.classList.toggle('open')"><span>🔍 View Retrieved Context Sources</span><span style="font-size:0.8em">▼</span></div><div class="expander-content">`;
                    data.docs.forEach((doc, idx) => {
                        const badge = doc.met_threshold ? "✅" : "⚠️";
                        html += `<div class="chunk"><p><strong>#${idx + 1}</strong> | <code>${doc.section}</code> | Score: <code>${doc.score.toFixed(2)}</code> ${badge}</p><blockquote>${doc.content}</blockquote></div>`;
                    });
                    html += `</div></div>`;
                }

                addMessage(html, 'ai', true);
            } else {
                addMessage(`<span style="color: #ef4444;">Error: ${data.detail}</span>`, 'ai', true);
            }
        } catch (err) {
            typingEl.remove();
            addMessage(`<span style="color: #ef4444;">Error: ${err.message}</span>`, 'ai', true);
        } finally {
            btnDecode.disabled = false;
            queryInput.focus();
        }
    });

    // Simulator Logic
    document.getElementById('btn-simulate').addEventListener('click', async () => {
        const checkboxes = document.querySelectorAll('input[name="cues"]:checked');
        const cues = Array.from(checkboxes).map(c => c.value);
        
        if (cues.length === 0) {
            alert("Select at least one observed behavioral cue.");
            return;
        }

        const resultArea = document.getElementById('sim-result');
        const btn = document.getElementById('btn-simulate');
        
        btn.innerHTML = 'Analyzing...';
        btn.disabled = true;
        resultArea.classList.remove('hidden');
        resultArea.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';

        try {
            await ensureSession("Behavior Simulation");

            const res = await fetch('/api/simulate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    cues: cues,
                    top_k: parseInt(topKSlider.value),
                    temperature: parseFloat(tempSlider.value),
                    session_id: currentSessionId
                })
            });

            const data = await res.json();
            if (res.ok) {
                let html = `<h3>🔬 Behavioral Cluster Diagnosis</h3>`;
                if (!data.response) html += `<p style="color: #eab308;">⚠️ Insufficient Context</p>`;
                else html += marked.parse(data.response);
                resultArea.innerHTML = html;
            } else {
                resultArea.innerHTML = `<p style="color: #ef4444;">Error: ${data.detail}</p>`;
            }
        } catch (err) {
            resultArea.innerHTML = `<p style="color: #ef4444;">Error: ${err.message}</p>`;
        } finally {
            btn.innerHTML = '🧬 Analyze Combination of Cues';
            btn.disabled = false;
        }
    });

    // Session History Logic
    async function loadSessions() {
        const list = document.getElementById('session-list');
        list.innerHTML = '<p style="text-align:center; font-size: 0.8rem; color: var(--text-secondary);">Loading...</p>';
        try {
            const res = await fetch('/api/sessions');
            const data = await res.json();
            list.innerHTML = '';
            
            if (data.sessions.length === 0) {
                list.innerHTML = '<p style="text-align:center; font-size: 0.8rem; color: var(--text-secondary);">No previous chats.</p>';
                return;
            }

            data.sessions.forEach(sess => {
                const item = document.createElement('div');
                item.className = `session-item ${currentSessionId === sess.id ? 'active' : ''}`;
                const d = new Date(sess.created_at);
                item.innerHTML = `
                    <div class="session-title">${sess.title}</div>
                    <div class="session-date">${d.toLocaleDateString()} ${d.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}</div>
                `;
                item.addEventListener('click', () => {
                    loadSessionMessages(sess.id);
                    document.querySelectorAll('.session-item').forEach(i => i.classList.remove('active'));
                    item.classList.add('active');
                });
                list.appendChild(item);
            });
        } catch (e) {
            list.innerHTML = `<p style="color: red;">Error: ${e.message}</p>`;
        }
    }

    async function loadSessionMessages(sessionId) {
        currentSessionId = sessionId;
        chatContainer.innerHTML = ''; // clear current
        document.getElementById('sim-result').classList.add('hidden'); // hide simulator results
        
        try {
            const res = await fetch(`/api/sessions/${sessionId}`);
            const data = await res.json();
            
            if (data.messages.length === 0) {
                chatContainer.innerHTML = '<div class="message ai-message"><div class="message-content">No messages found.</div></div>';
                return;
            }

            data.messages.forEach(msg => {
                const isHtml = msg.role === 'ai'; // we use marked for AI
                const parsedContent = isHtml ? marked.parse(msg.content) : msg.content;
                const msgDiv = document.createElement('div');
                msgDiv.className = `message ${msg.role}-message`;
                msgDiv.innerHTML = `<div class="message-content">${parsedContent}</div>`;
                chatContainer.appendChild(msgDiv);
            });
            scrollToBottom(chatContainer);
        } catch (e) {
            alert('Failed to load session messages');
        }
    }

    function startNewChat() {
        currentSessionId = null;
        chatContainer.innerHTML = `
            <div class="message ai-message">
                <div class="message-content">
                    <h3>Welcome to the Behavior Advisor</h3>
                    <p>Ask any question about human behavior, body language, or social interactions.</p>
                    <div class="presets">
                        <div class="preset-title">QUICK SCENARIOS:</div>
                        <div class="preset-grid">
                            <button class="btn btn-preset" onclick="setQuery('How can I tell if someone is giving me a fake smile versus a real smile?')">😃 Spot Fake vs Real Smile</button>
                            <button class="btn btn-preset" onclick="setQuery('What are the subtle signs that someone is losing interest in a conversation and wants to leave?')">🚫 Disinterest & Exit Cues</button>
                            <button class="btn btn-preset" onclick="setQuery('I need to calm down a tense conversation. What tone of voice and body language should I use?')">🔥 De-escalate Conflict</button>
                            <button class="btn btn-preset" onclick="setQuery('What are the most effective ways to build instant rapport with a stranger using non-verbal mirroring?')">🤝 Build Instant Rapport</button>
                        </div>
                    </div>
                </div>
            </div>
        `;
        document.getElementById('sim-result').classList.add('hidden');
        document.getElementById('sim-result').innerHTML = '';
        // Uncheck all simulator checkboxes
        document.querySelectorAll('input[name="cues"]').forEach(cb => cb.checked = false);
        document.getElementById('cue-counter').textContent = `0 / ${document.querySelectorAll('input[name="cues"]').length}`;
        document.getElementById('cue-progress').style.width = '0%';
        
        // Hide history sidebar on mobile
        historySidebar.classList.remove('open');
    }

    document.getElementById('new-chat-btn').addEventListener('click', startNewChat);
    document.getElementById('new-chat-btn-header').addEventListener('click', startNewChat);

    // Global setQuery function for preset buttons
    window.setQuery = function(text) {
        queryInput.value = text;
        chatForm.dispatchEvent(new Event('submit'));
    };

    // Load Reference Data
    async function loadReference() {
        const list = document.getElementById('reference-list');
        try {
            const res = await fetch('/api/reference');
            const data = await res.json();
            
            if (res.ok) {
                list.innerHTML = '';
                data.sections.forEach(sec => {
                    const div = document.createElement('div');
                    div.className = 'expander';
                    div.innerHTML = `
                        <div class="expander-header" onclick="this.nextElementSibling.classList.toggle('open')">
                            <span>📌 SECTION ${sec.title}</span>
                            <span style="font-size:0.8em">▼</span>
                        </div>
                        <div class="expander-content">
                            <pre style="white-space: pre-wrap; font-family: monospace;">${sec.body}</pre>
                        </div>
                    `;
                    list.appendChild(div);
                });
            } else {
                list.innerHTML = `<p>Error loading knowledge base: ${data.detail}</p>`;
            }
        } catch (e) {
            list.innerHTML = `<p>Error loading knowledge base: ${e.message}</p>`;
        }
    }

    // Interactive UI: Real-time Simulator Counter
    const simCheckboxes = document.querySelectorAll('input[name="cues"]');
    const cueCounter = document.getElementById('cue-counter');
    const cueProgress = document.getElementById('cue-progress');
    const totalCues = simCheckboxes.length;
    
    simCheckboxes.forEach(cb => {
        cb.addEventListener('change', () => {
            const selected = document.querySelectorAll('input[name="cues"]:checked').length;
            cueCounter.textContent = `${selected} / ${totalCues}`;
            cueProgress.style.width = `${(selected / totalCues) * 100}%`;
        });
    });

    // Interactive UI: Ripple Effect for Buttons
    const buttons = document.querySelectorAll('.btn-primary');
    buttons.forEach(btn => {
        btn.addEventListener('click', function (e) {
            const oldRipple = btn.querySelector('.ripple-circle');
            if(oldRipple) oldRipple.remove();

            const circle = document.createElement('span');
            const diameter = Math.max(btn.clientWidth, btn.clientHeight);
            const radius = diameter / 2;
            
            const rect = btn.getBoundingClientRect();
            circle.style.width = circle.style.height = `${diameter}px`;
            circle.style.left = `${e.clientX - rect.left - radius}px`;
            circle.style.top = `${e.clientY - rect.top - radius}px`;
            
            circle.classList.add('ripple');
            circle.style.position = 'absolute';
            circle.style.borderRadius = '50%';
            circle.style.transform = 'scale(0)';
            circle.style.animation = 'ripple-anim 0.6s linear';
            circle.style.background = 'rgba(255, 255, 255, 0.4)';
            circle.style.pointerEvents = 'none';

            if(getComputedStyle(btn).position === 'static') btn.style.position = 'relative';
            btn.style.overflow = 'hidden';

            const rippleContainer = document.createElement('span');
            rippleContainer.className = 'ripple-circle';
            rippleContainer.appendChild(circle);

            btn.appendChild(rippleContainer);
        });
    });
});
