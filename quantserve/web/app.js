(() => {
  const state = {
    candidate: "",
    statusFilter: "all",
    failureType: "",
    query: "",
    monthlyVolume: 100000,
    selectedId: null,
    selectedDetail: null,
    viewMode: "pretty",
    proxyUrl: `${window.location.origin}/v1`,
    captures: [],
    sessions: [],
    workflows: null,
    workflowFilter: "",
    workflowFilterName: "",
    showSingleSessions: false,
    streamMode: "requests",
    summary: null,
    presets: [],
    pricingCatalog: {},
    serverCwd: "",
    scanData: null,
    activeMobilePane: "stream",
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtUsd(v) {
    if (v === null || v === undefined) return "—";
    if (Math.abs(v) >= 1) return `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    return `$${Number(v).toFixed(5)}`;
  }

  function fmtVol(n) {
    return n >= 1000000 ? `${(n / 1000000).toFixed(1)}M req/mo` : `${Math.round(n / 1000)}k req/mo`;
  }

  function fmtTok(n) {
    const v = Number(n || 0);
    if (v >= 1000000) return `${(v / 1000000).toFixed(1)}M`;
    if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
    return String(Math.round(v));
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      cache: "no-store",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try { data = JSON.parse(text); } catch { data = { raw: text }; }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function updateSnippets() {
    const url = state.proxyUrl;
    const rootOrigin = url.replace(/\/v1\/?$/, "");
    const snippets = {
      env: `OPENAI_BASE_URL=${url}`,
      anthropic: `ANTHROPIC_BASE_URL=${rootOrigin}`,
      opencode: `// opencode.json\n{\n  "provider": {\n    "quantserve": {\n      "npm": "@ai-sdk/openai-compatible",\n      "options": { "baseURL": "${url}" },\n      "models": { "quantserve": { "id": "quantserve", "name": "QuantServe", "tool_call": true } }\n    }\n  },\n  "mcp": {\n    "quantserve": { "type": "local", "command": ["uvx", "quantserve", "mcp"], "enabled": true }\n  }\n}`,
      hermes: `# ~/.hermes/config.yaml\nmodel:\n  provider: custom\n  default: quantserve\n  base_url: ${url}\n  api_mode: openai\nmcp_servers:\n  quantserve:\n    command: uvx\n    args: ["quantserve", "mcp"]`,
      cline: `Provider: OpenAI Compatible\nBase URL: ${url}\nModel ID: quantserve\nAPI Key:  your existing key (passed through, never saved)\nAnthropic Base URL: ${rootOrigin}`,
      python: `from openai import OpenAI\nfrom quantserve import shadow_client\n\nclient = shadow_client(OpenAI(), candidate="http://127.0.0.1:11434/v1", model="qwen2.5:14b")`,
    };
    const activeTab = document.querySelector(".snip-tab.active")?.dataset.snip || "env";
    $("snippet-box").textContent = snippets[activeTab] || snippets.env;
  }

  function renderSummary(s) {
    state.summary = s;
    if (s.proxy_url) {
      state.proxyUrl = s.proxy_url;
      $("proxy-url-label").textContent = s.proxy_url;
      updateSnippets();
    }

    // Candidate dropdown (shows observed candidates OR configured candidates immediately after Save)
    const sel = $("candidate-select");
    const observed = s.candidate_labels || [];
    const configured = s.configured_candidates || [];
    const labels = observed.length > 0 ? observed : configured;
    if (labels.length === 0) {
      sel.innerHTML = `<option value="">No candidate configured</option>`;
      state.candidate = "";
    } else {
      if (!state.candidate || !labels.includes(state.candidate)) {
        state.candidate = (s.active_candidate && labels.includes(s.active_candidate))
          ? s.active_candidate
          : labels[0];
      }
      const suffix = observed.length === 0 ? " (configured — waiting for traffic)" : "";
      sel.innerHTML = labels.map((lbl) => `<option value="${esc(lbl)}"${lbl === state.candidate ? " selected" : ""}>${esc(lbl)}${esc(suffix)}</option>`).join("");
    }

    const lbBtn = $("btn-leaderboard");
    if (lbBtn) {
      const lbCount = observed.length > 0 ? observed.length : configured.length;
      lbBtn.classList.toggle("hidden", lbCount === 0);
      lbBtn.textContent = lbCount > 1 ? `Leaderboard (${lbCount})` : "Leaderboard";
    }

    // Toggle Empty State vs Workspace & downgrade Load Demo button once real traffic exists
    const sessTotal = (s.sessions && s.sessions.total_sessions) || 0;
    const hasData = (s.total_captures || 0) > 0 || sessTotal > 0;
    $("empty-state").classList.toggle("hidden", hasData);
    $("workspace").classList.toggle("hidden", !hasData);
    $("mobile-tabs").classList.toggle("hidden", !hasData);
    const demoBtn = $("btn-demo");
    if (demoBtn) {
      demoBtn.classList.toggle("btn-primary", !hasData);
      demoBtn.classList.toggle("btn-secondary", hasData);
    }

    // KPI Cards
    const queuedCnt = Number(s.queued_count || 0);
    $("kpi-parity").textContent = s.compared > 0 ? `${s.parity_pct.toFixed(1)}%` : "—";
    const badge = $("kpi-verdict-badge");
    if (s.verdict === "TESTING" || queuedCnt > 0) {
      badge.textContent = `TESTING (${queuedCnt} QUEUED)`;
      badge.className = "verdict-pill neutral";
    } else if (s.verdict === "LOW_SAMPLE") {
      badge.textContent = `LOW SAMPLE (${s.compared} TESTED)`;
      badge.className = "verdict-pill warn";
    } else {
      badge.textContent = (s.verdict || "NO_DATA").replace(/_/g, " ");
      badge.className = "verdict-pill " + (
        s.verdict === "READY_TO_SWITCH" ? "ok" :
        s.verdict === "REVIEW_DIVERGENCES" ? "warn" :
        s.verdict === "DO_NOT_SWITCH" ? "bad" : "neutral"
      );
    }
    const errLabel = s.errors === 1 ? "1 error" : `${s.errors} errors`;
    const reviewCnt = Number(s.needs_review || 0);
    const reviewPart = reviewCnt > 0 ? ` · ${reviewCnt} needs review` : "";
    const incompatCnt = Number(s.incompatible || 0);
    const incompatPart = incompatCnt > 0 ? ` · ${incompatCnt} incompatible` : "";
    const slowPart = s.slow_matches > 0 ? ` (${s.slow_matches} slow)` : "";
    const reasonLabels = {
      primary_empty: "primary returned empty",
      candidate_unavailable: "candidate unreachable",
      candidate_timeout: "candidate timeout",
      candidate_busy: "candidate busy",
      spend_limit: "daily spend cap",
    };
    const rEntries = Object.entries(s.untested_reasons || {}).filter(([, v]) => Number(v) > 0);
    let untestedReasonTxt = "skipped";
    if (rEntries.length === 1) {
      untestedReasonTxt = reasonLabels[rEntries[0][0]] || rEntries[0][0].replace(/_/g, " ");
    } else if (rEntries.length > 1) {
      untestedReasonTxt = rEntries.map(([k, v]) => `${v} ${reasonLabels[k] || k.replace(/_/g, " ")}`).join(", ");
    }
    const untestedPart = s.untested > 0 ? ` · ${s.untested} untested (${untestedReasonTxt})` : "";
    const queuedPart = queuedCnt > 0 ? ` · ${s.compared} tested · ${queuedCnt} queued` : "";
    const sb = s.self_baseline;
    const sbPart = (sb && sb.compared > 0 && sb.relative_parity_pct != null)
      ? ` · vs Primary A/A ${Number(sb.parity_pct).toFixed(1)}% (${Number(sb.relative_parity_pct).toFixed(0)}% of ceiling)`
      : "";
    $("kpi-sub-parity").textContent = queuedCnt > 0
      ? `${s.compared} tested (${s.matched} matched${slowPart}${reviewPart}, ${s.diverged} diverged${incompatPart}) · ${queuedCnt} queued${untestedPart}`
      : `${s.matched}/${s.compared} matched${slowPart}${reviewPart} · ${s.diverged} diverged · ${errLabel}${incompatPart}${untestedPart}${sbPart}${queuedPart}`;

    // 1-Click Auto-Bridge & Verified Workflow Split action row
    const bridgeRow = $("kpi-bridge-row");
    const bridgeBtn = $("btn-auto-bridge");
    const bridgePill = $("bridge-active-pill");
    const splitBtn = $("btn-open-workflows");
    const hasFixableIssues = (Number(s.diverged || 0) + Number(s.incompatible || 0) + Number(s.errors || 0)) > 0;
    const bridgeActive = Boolean(s.bridge_enabled);
    const ws = s.workflow_split || null;
    const hasSplitAction = Boolean(ws && (ws.ready_count > 0 || ws.offloaded_count > 0 || ws.reverted_count > 0));
    if (bridgeRow) {
      bridgeRow.classList.toggle("hidden", !hasFixableIssues && !bridgeActive && !hasSplitAction);
      if (bridgePill) bridgePill.classList.toggle("hidden", !bridgeActive);
      if (bridgeBtn) {
        bridgeBtn.classList.toggle("hidden", !hasFixableIssues && !bridgeActive);
        bridgeBtn.textContent = bridgeActive ? "Inspect / Edit Bridge" : "✨ Auto-Bridge & Prove";
      }
      if (splitBtn) {
        splitBtn.classList.toggle("hidden", !hasSplitAction);
        if (ws && ws.offloaded_count > 0) {
          splitBtn.textContent = `⚡ Split: ${ws.offloaded_count} Offloaded (${fmtUsd(ws.offloaded_monthly_savings_usd)}/mo)`;
          splitBtn.classList.add("split-active");
        } else if (ws && ws.ready_count > 0) {
          splitBtn.textContent = `⚡ Split: ${ws.ready_count} Ready (${fmtUsd(ws.ready_monthly_savings_usd)}/mo)`;
          splitBtn.classList.remove("split-active");
        } else if (ws && ws.reverted_count > 0) {
          splitBtn.textContent = `⚠ Split: ${ws.reverted_count} Auto-Reverted`;
          splitBtn.classList.remove("split-active");
        }
      }
    }

    $("volume-label").textContent = fmtVol(state.monthlyVolume);
    const priceActionEl = $("kpi-pricing-action");
    if (s.compared > 0 && s.primary_pricing_unknown) {
      $("kpi-savings").textContent = "Savings unknown";
      $("kpi-savings").className = "kpi-value accent-amber";
      $("kpi-savings-pct").textContent = "";
      if (priceActionEl) {
        const pName = s.observed_primary_model || s.primary_model || "primary";
        priceActionEl.innerHTML = `Set a price for <code>${esc(pName)}</code> — <button type="button" class="link-btn" id="btn-set-price-inline">Set price</button>`;
        priceActionEl.classList.remove("hidden");
        const btn = $("btn-set-price-inline");
        if (btn) btn.addEventListener("click", openConfigModal);
      }
    } else if (s.compared > 0) {
      const sign = s.est_monthly_savings_usd >= 0 ? "Save " : "+";
      $("kpi-savings").textContent = `${sign}${fmtUsd(Math.abs(s.est_monthly_savings_usd))}/mo`;
      $("kpi-savings").className = "kpi-value " + (s.est_monthly_savings_usd > 0 ? "accent-green" : "");
      $("kpi-savings-pct").textContent = s.savings_pct
        ? `(${Math.abs(s.savings_pct)}% ${s.savings_pct > 0 ? "cheaper" : "more"})`
        : "";
      if (priceActionEl) {
        if (s.candidate_is_local) {
          priceActionEl.textContent = "Candidate: local ($0)";
          priceActionEl.classList.remove("hidden");
        } else {
          priceActionEl.classList.add("hidden");
        }
      }
    } else {
      $("kpi-savings").textContent = "—";
      $("kpi-savings").className = "kpi-value";
      $("kpi-savings-pct").textContent = "";
      if (priceActionEl) {
        if (s.primary_label || (s.configured_candidates && s.configured_candidates.length)) {
          priceActionEl.textContent = `${s.primary_label || "Primary"} → ${(s.configured_candidates && s.configured_candidates[0]) || "Candidate"}`;
          priceActionEl.classList.remove("hidden");
        } else {
          priceActionEl.classList.add("hidden");
        }
      }
    }

    if (s.latency_summary) {
      $("kpi-speedup").textContent = s.latency_summary.replace(" P95", "");
      $("kpi-speedup").className = "kpi-value " + (s.slowdown_x && s.slowdown_x > 2.0 ? "accent-amber" : "");
      $("kpi-latency-sub").textContent = `P95: ${s.primary_p95_ms} ms → ${s.candidate_p95_ms} ms`;
    } else if (s.speedup_x) {
      const faster = s.speedup_x >= 1;
      const factor = faster ? s.speedup_x : Number((1 / s.speedup_x).toFixed(1));
      $("kpi-speedup").textContent = `${factor}x ${faster ? "faster" : "slower"}`;
      $("kpi-speedup").className = "kpi-value " + (!faster && factor > 2.0 ? "accent-amber" : "");
      $("kpi-latency-sub").textContent = `P95: ${s.primary_p95_ms} ms → ${s.candidate_p95_ms} ms`;
    } else {
      $("kpi-speedup").textContent = "—";
      $("kpi-speedup").className = "kpi-value";
      $("kpi-latency-sub").textContent = "Primary vs Candidate P95";
    }

    const si = s.structural_issues || { json_failures: 0, tool_failures: 0 };
    $("kpi-structural").textContent = `JSON: ${si.json_failures === 0 ? "OK" : si.json_failures + " fail"} · Tools: ${si.tool_failures === 0 ? "OK" : si.tool_failures + " fail"}`;
    const canaryPct = Math.round(Number(s.canary_weight || 0) * 100);
    const routeTxt = canaryPct > 0 ? `Canary ${canaryPct}% live` : "Shadow mode";
    $("kpi-spend-sub").textContent = `${routeTxt} · Spend: $${Number(s.today_shadow_spend_usd || 0).toFixed(3)}/$${Number(s.max_daily_spend_usd || 0).toFixed(2)} · Cache: ${s.cache_hits || 0}`;

    const qs = s.quota_saved || {};
    const savedTok = Number(qs.total_tokens_saved || 0);
    const savedUsd = Number(qs.total_cost_saved_usd || 0);
    const loopsBlocked = Number(qs.loops_blocked || 0);
    const retryHits = Number(qs.primary_cache_hits || 0);
    const auxOffloads = Number(qs.auxiliary_offloads || 0);
    const failovers = Number(qs.quota_fallbacks || 0);
    const bustCount = Number(qs.prefix_bust_warnings || 0);

    const warnEl = $("kpi-prefix-warn");
    if (warnEl) {
      warnEl.classList.toggle("hidden", bustCount === 0);
      warnEl.textContent = `⚠ Prefix Bust (${bustCount})`;
      warnEl.title = qs.last_prefix_bust_detail || "System prompt prefix changed mid-session, invalidating provider prompt cache.";
    }
    const quotaEl = $("kpi-quota-sub");
    if (quotaEl) {
      const savedPart = savedUsd > 0 ? `Saved: ${fmtTok(savedTok)} tok (${fmtUsd(savedUsd)})` : `Saved: ${fmtTok(savedTok)} tok`;
      const parts = [savedPart, `Loops: ${loopsBlocked}`];
      if (retryHits > 0) parts.push(`RetryCache: ${retryHits}`);
      if (auxOffloads > 0) parts.push(`Aux: ${auxOffloads}`);
      if (failovers > 0) parts.push(`429→Cand: ${failovers}`);
      quotaEl.textContent = parts.join(" · ");
      quotaEl.classList.toggle("accent-green", savedTok > 0 || loopsBlocked > 0 || failovers > 0);
    }

    const downBanner = $("candidate-down-banner");
    if (downBanner) {
      if (s.candidate_down_warning) {
        $("candidate-down-text").textContent = `⚠ ${s.candidate_down_warning}`;
        downBanner.classList.remove("hidden");
      } else {
        downBanner.classList.add("hidden");
      }
    }

    // Failure cluster pills
    const cp = $("cluster-pills");
    const clusters = s.failure_clusters || [];
    cp.innerHTML = clusters.map((c) => {
      const active = state.failureType === c.type ? " active" : "";
      return `<button class="pill cluster${active}" data-cluster="${esc(c.type)}">${esc(c.type)} (${c.count})</button>`;
    }).join("");
    cp.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ft = btn.dataset.cluster;
        state.failureType = state.failureType === ft ? "" : ft;
        refreshCaptures();
      });
    });
  }

  function renderCaptureList(items) {
    state.captures = items;
    const list = $("capture-list");
    if (!items.length) {
      list.innerHTML = `<div class="inspector-empty">No requests match the current filter.</div>`;
      return;
    }
    list.innerHTML = items.map((it) => {
      const sel = it.id === state.selectedId ? " selected" : "";
      const verdictIcon = it.human_verdict === "acceptable" ? " 👍" : (it.human_verdict === "regression" ? " 👎" : "");
      const qPos = it.queue_position;
      const latTxt = it.candidate_e2e_ms
        ? `${Math.round(it.primary_e2e_ms || 0)}→${Math.round(it.candidate_e2e_ms)}ms`
        : (qPos === 0 ? "running…" : (qPos > 0 ? `queued (${qPos} ahead)` : "pending"));
      return `
        <div class="capture-row${sel}" data-id="${esc(it.id)}" role="option" aria-selected="${it.id === state.selectedId}">
          <div class="row-top">
            <span class="row-id"><span class="status-dot ${esc(it.diff_status)}"></span>${esc(it.id)}${verdictIcon}</span>
            <span class="mono-muted">${esc(it.failure_type)}</span>
          </div>
          <div class="row-prompt">${esc(it.prompt_preview || "(empty prompt)")}</div>
          <div class="row-meta">
            <span>${it.has_tools ? "🔧 tools" : "💬 text"}</span>
            <span>${esc(latTxt)}</span>
          </div>
        </div>`;
    }).join("");

    list.querySelectorAll(".capture-row").forEach((row) => {
      row.addEventListener("click", () => {
        selectCapture(row.dataset.id);
        if (window.innerWidth <= 960) switchMobilePane("diff");
      });
    });

    if (!state.selectedId && items.length > 0) {
      const firstIssue = items.find((it) => it.diff_status === "diverged" || it.diff_status === "needs_review" || it.diff_status === "error");
      selectCapture((firstIssue || items[0]).id);
    }
  }

  function formatOutputBlock(content, toolCalls, missingKeys = []) {
    if (state.viewMode === "raw") {
      const rawObj = toolCalls && toolCalls.length ? { content, tool_calls: toolCalls } : content;
      return esc(typeof rawObj === "string" ? rawObj : JSON.stringify(rawObj, null, 2));
    }
    let html = "";
    if (toolCalls && toolCalls.length) {
      html += toolCalls.map((tc) => {
        const fn = tc.function || {};
        let argsPretty = fn.arguments || "{}";
        try {
          argsPretty = JSON.stringify(typeof argsPretty === "string" ? JSON.parse(argsPretty) : argsPretty, null, 2);
        } catch {}
        return `<div class="tool-card"><div class="tool-card-name">🔧 ${esc(fn.name || "unknown_tool")}</div><div>${esc(argsPretty)}</div></div>`;
      }).join("");
    }
    if (content) {
      let body = content;
      try {
        const parsed = JSON.parse(content.trim());
        body = JSON.stringify(parsed, null, 2);
      } catch {}
      html += `<div>${esc(body)}</div>`;
    }
    if (missingKeys && missingKeys.length) {
      html += `<div style="margin-top:8px;">${missingKeys.map((k) => `<span class="json-key-missing">- missing key: ${esc(k)}</span>`).join("")}</div>`;
    }
    return html || `<span class="mono-muted">(empty)</span>`;
  }

  function renderDetail(detail) {
    state.selectedDetail = detail;
    $("diff-placeholder").classList.add("hidden");
    $("diff-content").classList.remove("hidden");
    $("inspector-empty").classList.add("hidden");
    $("inspector-body").classList.remove("hidden");

    const cand = (detail.candidates || []).find((c) => c.label === state.candidate) || (detail.candidates || [])[0] || null;
    const isNonGradable = !cand
      || cand.diff_status === "untested"
      || cand.diff_status === "incompatible"
      || cand.diff_status === "pending"
      || cand.diff_status === "queued"
      || (cand.diff_status === "error" && !((cand.content || "").trim()) && !(cand.tool_calls && cand.tool_calls.length));
    const effStatus = cand
      ? (isNonGradable ? cand.diff_status : (cand.human_verdict === "acceptable" ? "match" : (cand.human_verdict === "regression" ? "diverged" : cand.diff_status)))
      : "pending";

    $("detail-id").textContent = detail.id;
    const badge = $("detail-failure-badge");
    const qPos = detail.queue_position;
    const isQueued = !cand && qPos !== null && qPos !== undefined;
    badge.textContent = cand ? cand.failure_type : (isQueued ? (qPos === 0 ? "running" : `queued (${qPos} ahead)`) : "pending");
    badge.className = `status-badge ${effStatus}`;
    $("detail-cache-badge").classList.toggle("hidden", !(cand && cand.from_cache));

    // Per-Request Multi-Model Comparison Pills (when 2+ models evaluated on this capture)
    const pillsEl = $("diff-model-pills");
    const allCands = detail.candidates || [];
    if (pillsEl) {
      if (allCands.length > 1) {
        pillsEl.classList.remove("hidden");
        pillsEl.innerHTML = `<span class="mono-muted" style="font-size:11px;">Models on this request:</span>` + allCands.map((c) => {
          const isAct = cand && c.label === cand.label;
          const st = c.human_verdict === "acceptable" ? "match" : (c.human_verdict === "regression" ? "diverged" : c.diff_status);
          const icon = st === "match" ? "✓" : (st === "needs_review" ? "?" : "✗");
          return `<button type="button" class="model-diff-pill status-${esc(st)}${isAct ? " active" : ""}" data-diff-cand="${esc(c.label)}" title="${esc(c.model)} — ${esc(c.failure_type)}"><span class="mdp-icon">${icon}</span> ${esc(c.label)} <span class="mdp-ft">${esc(c.failure_type)}</span></button>`;
        }).join("");
        pillsEl.querySelectorAll("[data-diff-cand]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.candidate = btn.dataset.diffCand;
            if ($("candidate-select")) $("candidate-select").value = state.candidate;
            renderDetail(detail);
            refreshAll();
          });
        });
      } else {
        pillsEl.classList.add("hidden");
        pillsEl.innerHTML = "";
      }
    }

    // Diff Alerts
    const alerts = $("diff-alerts");
    const detailsList = (cand && cand.diff_details && cand.diff_details.details) || [];
    if (detailsList.length) {
      alerts.classList.remove("hidden");
      alerts.classList.toggle("ok-alert", effStatus === "match");
      alerts.innerHTML = detailsList.map((d) => `<div>• ${esc(d)}</div>`).join("");
    } else {
      alerts.classList.add("hidden");
    }

    // Messages
    const msgs = (detail.request && detail.request.messages) || [];
    $("detail-messages").innerHTML = msgs.map((m) => `
      <div class="msg-bubble">
        <span class="msg-role">${esc(m.role || "user")}</span>${esc(m.content || "")}
      </div>
    `).join("");

    // Side-by-side Primary vs Candidate
    $("primary-model-tag").textContent = `${detail.primary.model}`;
    $("candidate-model-tag").textContent = cand ? `${cand.model}` : (isQueued ? "queued" : "not mirrored");
    const missingKeys = (cand && cand.diff_details && cand.diff_details.json_diff && cand.diff_details.json_diff.missing_keys) || [];
    $("primary-output").innerHTML = formatOutputBlock(detail.primary.content, detail.primary.tool_calls);
    $("candidate-output").innerHTML = cand
      ? (cand.error ? `<span style="color:var(--red);">${esc(cand.error)}</span>` : formatOutputBlock(cand.content, cand.tool_calls, missingKeys))
      : (isQueued
          ? `<div class="mono-muted">${qPos === 0 ? "Queued — running on candidate now…" : `Queued — ${qPos} ahead of this one.`} Updates automatically when ready.</div>`
          : `<div class="mono-muted">Pending — no candidate output yet. Click <strong>Replay Diverged Cases</strong> or <button type="button" id="btn-replay-pending-inline" class="btn btn-sm btn-secondary" style="margin-left:6px;">Replay All Now</button> to test.</div>`);
    const repPendingBtn = $("btn-replay-pending-inline");
    if (repPendingBtn) {
      repPendingBtn.addEventListener("click", async () => {
        showToast("Replaying pending captures against candidate…");
        try {
          const res = await api("/api/replay", { method: "POST", body: JSON.stringify({ only_diverged: false }) });
          showToast(`Replayed ${res.replayed} capture(s)`);
          await refreshAll();
        } catch (e) { showToast(e.message); }
      });
    }

    // Right Inspector
    const pMs = detail.primary.e2e_ms || 0;
    const cMs = (cand && cand.e2e_ms) || 0;
    const maxMs = Math.max(pMs, cMs, 1);
    $("insp-p-ms").textContent = pMs ? `${Math.round(pMs)} ms` : "—";
    $("insp-c-ms").textContent = cMs ? `${Math.round(cMs)} ms` : "—";
    $("bar-p-ms").style.width = `${Math.min(100, (pMs / maxMs) * 100)}%`;
    const cBar = $("bar-c-ms");
    cBar.style.width = `${Math.min(100, (cMs / maxMs) * 100)}%`;
    const ratio = pMs > 0 && cMs > 0 ? cMs / pMs : 1.0;
    cBar.className = "bar-fill " + (ratio > 3.0 ? "bar-bad" : (ratio > 1.5 ? "bar-warn" : "bar-cand"));

    $("insp-p-cost").textContent = fmtUsd(detail.primary.cost_usd);
    const candIsLocal = cand && /^https?:\/\/(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\]|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(cand.url || "");
    $("insp-c-cost").textContent = cand ? (candIsLocal && !(cand.cost_usd > 0) ? "local ($0)" : fmtUsd(cand.cost_usd)) : "—";
    const pTok = (detail.primary.prompt_tokens || 0) + (detail.primary.completion_tokens || 0);
    const cTok = cand ? (cand.prompt_tokens || 0) + (cand.completion_tokens || 0) : 0;
    $("insp-tokens").textContent = `${pTok} / ${cTok}`;
    $("insp-sim").textContent = cand ? `${Math.round((cand.similarity_score || 0) * 100)}%` : "—";

    $("btn-mark-clear").classList.toggle("hidden", !(cand && cand.human_verdict));

    // QA-6 & QA-21: Disable human correctness grading when row is queued, pending, untested, or has no candidate answer
    const canGrade = !isQueued && !isNonGradable;
    state.canGradeSelected = canGrade;
    const okBtn = $("btn-mark-acceptable");
    const badBtn = $("btn-mark-regression");
    const hintEl = $("verdict-disabled-hint");
    let disableMsg = "";
    if (isQueued) {
      disableMsg = qPos === 0
        ? "Running on candidate — grading and replay unlock when finished."
        : `Queued (${qPos} ahead) — grading and replay unlock when finished.`;
    } else if (!cand) {
      disableMsg = "Pending — no candidate answer yet to grade.";
    } else if (cand.diff_status === "untested") {
      disableMsg = "Untested (no candidate answer) — correctness grading is disabled.";
    } else if (cand.diff_status === "incompatible") {
      disableMsg = "Request incompatible (candidate rejected this request) — correctness grading is disabled.";
    } else if (isNonGradable) {
      disableMsg = "No candidate answer returned — correctness grading is disabled.";
    }
    if (okBtn) {
      okBtn.disabled = !canGrade;
      okBtn.title = canGrade ? "Mark candidate answer acceptable (a)" : disableMsg;
    }
    if (badBtn) {
      badBtn.disabled = !canGrade;
      badBtn.title = canGrade ? "Mark candidate answer as regression (r)" : disableMsg;
    }
    if (hintEl) {
      hintEl.textContent = disableMsg;
      hintEl.classList.toggle("hidden", !disableMsg);
    }

    // QA-6: Do not expose active Replay Diverged / AI Judge actions while viewing an in-flight queued/running row
    const replayBtn = $("btn-replay-diverged");
    const judgeBtn = $("btn-run-judge");
    if (replayBtn) {
      replayBtn.disabled = isQueued;
      replayBtn.title = isQueued ? "Wait for this queued shadow request to finish before replaying" : "";
    }
    if (judgeBtn) {
      judgeBtn.disabled = isQueued;
      judgeBtn.title = isQueued ? "Wait for this queued shadow request to finish before judging" : "";
    }
  }

  async function selectCapture(id) {
    state.selectedId = id;
    document.querySelectorAll(".capture-row").forEach((r) => {
      r.classList.toggle("selected", r.dataset.id === id);
    });
    try {
      const detail = await api(`/api/captures/${encodeURIComponent(id)}`);
      renderDetail(detail);
    } catch (e) {
      showToast(e.message);
    }
  }

  function renderSessions(items) {
    state.sessions = items || [];
    const el = $("session-list");
    if (!el) return;
    const isAgentSession = (s) => s.route === "canary" || Number(s.turns || 0) > 1;
    const multiCount = state.sessions.filter(isAgentSession).length;
    const singleCount = state.sessions.length - multiCount;
    if ($("single-sessions-count")) $("single-sessions-count").textContent = String(singleCount);
    if ($("sessions-count-badge")) {
      const shownCount = state.showSingleSessions ? state.sessions.length : multiCount;
      $("sessions-count-badge").textContent = shownCount > 0 ? `(${shownCount})` : "";
    }
    const visible = state.showSingleSessions ? state.sessions : state.sessions.filter(isAgentSession);
    if (!visible.length) {
      el.innerHTML = singleCount > 0
        ? `<div class="inspector-empty">No multi-turn agent or canary sessions yet.<br/>Check <strong>Show single-request calls (${singleCount})</strong> above to view one-shot API requests.</div>`
        : `<div class="inspector-empty">No agent sessions recorded yet. Send traffic with Hermes / OpenCode / Cline or set <code>X-QuantServe-Session</code>.</div>`;
      return;
    }
    el.innerHTML = visible.map((s) => {
      const isCanary = s.route === "canary";
      const isSingle = !isCanary && Number(s.turns || 0) <= 1;
      const routeCls = isCanary ? "ok" : "neutral";
      const routeLabel = isCanary ? "canary" : (isSingle ? "single request" : "primary");
      const outIcon = s.outcome === "pass" ? "👍 task pass" : (s.outcome === "fail" ? "👎 task fail" : (isCanary ? "unreviewed" : "shadow only"));
      const actionsHtml = isCanary
        ? `<div class="session-outcome-btns">
            <button type="button" class="btn btn-sm btn-ok" data-sess-mark="pass" data-sid="${esc(s.session_id)}" title="Mark this canary agent task as succeeded">👍 Task Pass</button>
            <button type="button" class="btn btn-sm btn-bad" data-sess-mark="fail" data-sid="${esc(s.session_id)}" title="Mark this canary agent task as failed">👎 Task Fail</button>
          </div>`
        : `<div class="mono-muted" style="font-size:10.5px; margin-top:2px;">Served by primary (enable Canary Live Split &gt; 0 to grade end-to-end candidate tasks)</div>`;
      return `
        <div class="capture-row session-card" data-sid="${esc(s.session_id)}">
          <div class="row-top">
            <span class="row-id">${esc(s.session_id)}</span>
            <span class="verdict-pill ${routeCls}">${esc(routeLabel)}</span>
          </div>
          <div class="row-prompt">${esc(s.first_prompt || "(no user prompt)")}</div>
          <div class="row-meta">
            <span>${esc(s.model)} · ${s.turns} turn${s.turns === 1 ? "" : "s"} · ${s.tool_calls} tool${s.tool_calls === 1 ? "" : "s"}</span>
            <span>${esc(outIcon)}</span>
          </div>
          ${actionsHtml}
        </div>`;
    }).join("");
    el.querySelectorAll("[data-sess-mark]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const sid = btn.dataset.sid;
        const outcome = btn.dataset.sessMark;
        try {
          await api(`/api/sessions/${encodeURIComponent(sid)}/outcome`, {
            method: "POST",
            body: JSON.stringify({ outcome }),
          });
          showToast(`Marked session ${sid} as ${outcome}`);
          await refreshAll();
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  }

  async function refreshSessions() {
    try {
      const data = await api("/api/sessions?limit=60");
      renderSessions(data.sessions || []);
    } catch {}
  }

  function renderWorkflows(data) {
    state.workflows = data || null;
    const wfs = (data && data.workflows) || [];
    if ($("workflows-count-badge")) {
      $("workflows-count-badge").textContent = wfs.length > 0 ? `(${wfs.length})` : "";
    }
    const offloadBtn = $("btn-offload-ready-workflows");
    const disableBtn = $("btn-disable-all-workflows");
    if (offloadBtn && data) {
      if (data.ready_count > 0) {
        offloadBtn.textContent = `⚡ Offload ${data.ready_count} Verified Workflow${data.ready_count === 1 ? "" : "s"} (Save ${fmtUsd(data.ready_monthly_savings_usd)}/mo)`;
        offloadBtn.disabled = false;
      } else if (data.offloaded_count > 0) {
        offloadBtn.textContent = `⚡ ${data.offloaded_count} Workflow${data.offloaded_count === 1 ? "" : "s"} Offloaded (${data.offloaded_traffic_pct}% · Save ${fmtUsd(data.offloaded_monthly_savings_usd)}/mo)`;
        offloadBtn.disabled = true;
      } else {
        offloadBtn.textContent = `No 100%-Parity Workflows Ready Yet (min ${data.min_samples || 4} samples)`;
        offloadBtn.disabled = true;
      }
    }
    if (disableBtn && data) {
      disableBtn.classList.toggle("hidden", !(data.offloaded_count > 0 || data.enabled));
    }
    const el = $("workflow-list");
    if (!el) return;
    if (!wfs.length) {
      el.innerHTML = `<div class="inspector-empty">No workflows fingerprinted yet. Load demo or send shadow traffic.</div>`;
      return;
    }
    const statusBadge = (w) => {
      if (w.status === "offloaded") return `<span class="verdict-pill ok">⚡ OFFLOADED</span>`;
      if (w.status === "ready") return `<span class="verdict-pill wf-ready">100% READY</span>`;
      if (w.status === "auto_reverted") return `<span class="verdict-pill warn">⚠ AUTO-REVERTED</span>`;
      if (w.status === "low_sample") return `<span class="verdict-pill neutral">LOW SAMPLE</span>`;
      return `<span class="verdict-pill neutral">KEEP PRIMARY</span>`;
    };
    el.innerHTML = wfs.map((w) => {
      const isOff = w.status === "offloaded";
      const revertNote = (w.rule && w.rule.auto_revert_reason && w.status === "auto_reverted")
        ? `<div class="wf-revert-note">${esc(w.rule.auto_revert_reason)}</div>`
        : "";
      const toggleLabel = isOff ? "Revert to Primary" : (w.status === "auto_reverted" ? "Re-enable Offload" : "Offload");
      const toggleDisabled = !isOff && !w.eligible && w.status !== "auto_reverted";
      const toggleTitle = toggleDisabled
        ? `Requires ${data.min_samples || 4}+ compared samples with 100% parity and 0 failures before offloading`
        : (isOff ? "Route this workflow back to Primary" : "Route this verified workflow to Candidate with 5% shadow verification");
      return `
        <div class="capture-row workflow-card${isOff ? " wf-offloaded" : ""}" data-wf-id="${esc(w.workflow_id)}">
          <div class="row-top">
            <span class="row-id">${esc(w.workflow_id)}</span>
            ${statusBadge(w)}
          </div>
          <div class="row-prompt">${esc(w.name)}</div>
          <div class="row-meta">
            <span>${Number(w.parity_pct).toFixed(1)}% (${w.matched}/${w.compared}) · ${w.traffic_share_pct}% traffic</span>
            <span class="accent-green">${fmtUsd(w.est_monthly_savings_usd)}/mo</span>
          </div>
          ${revertNote}
          <div class="wf-actions">
            <button type="button" class="btn btn-sm ${isOff ? "btn-secondary" : "btn-ok"}" data-wf-toggle="${esc(w.workflow_id)}" data-wf-enable="${isOff ? "0" : "1"}" ${toggleDisabled ? "disabled" : ""} title="${esc(toggleTitle)}">${toggleLabel}</button>
            <button type="button" class="btn btn-sm btn-ghost" data-wf-filter="${esc(w.workflow_id)}" data-wf-name="${esc(w.name)}">View ${w.total_requests} Req${w.total_requests === 1 ? "" : "s"}</button>
          </div>
        </div>`;
    }).join("");

    el.querySelectorAll("[data-wf-toggle]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const wfId = btn.dataset.wfToggle;
        const enable = btn.dataset.wfEnable === "1";
        try {
          await api("/api/workflows/split", {
            method: "POST",
            body: JSON.stringify({
              action: "toggle",
              workflow_id: wfId,
              candidate: state.candidate || null,
              enabled: enable,
              monthly_volume: state.monthlyVolume,
            }),
          });
          showToast(enable ? `Offloaded workflow ${wfId} (5% shadow verify + auto-revert active)` : `Reverted workflow ${wfId} to Primary`);
          await refreshAll();
        } catch (err) { showToast(err.message); }
      });
    });
    el.querySelectorAll("[data-wf-filter]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        state.workflowFilter = btn.dataset.wfFilter;
        state.workflowFilterName = btn.dataset.wfName || state.workflowFilter;
        setStreamMode("requests");
        renderActiveWorkflowChip();
        await refreshCaptures();
      });
    });
  }

  function renderActiveWorkflowChip() {
    const chip = $("active-workflow-chip");
    if (!chip) return;
    if (!state.workflowFilter) {
      chip.classList.add("hidden");
      chip.innerHTML = "";
      return;
    }
    chip.classList.remove("hidden");
    chip.innerHTML = `<span>Workflow: <strong>${esc(state.workflowFilterName)}</strong></span><button type="button" class="link-btn" id="btn-clear-wf-filter">✕ Clear</button>`;
    const clr = $("btn-clear-wf-filter");
    if (clr) {
      clr.addEventListener("click", async () => {
        state.workflowFilter = "";
        state.workflowFilterName = "";
        renderActiveWorkflowChip();
        await refreshCaptures();
      });
    }
  }

  async function refreshWorkflows() {
    try {
      const params = new URLSearchParams();
      if (state.candidate) params.set("candidate", state.candidate);
      params.set("monthly_volume", String(state.monthlyVolume));
      const data = await api(`/api/workflows?${params.toString()}`);
      renderWorkflows(data);
    } catch {}
  }

  function setStreamMode(mode) {
    state.streamMode = mode;
    document.querySelectorAll("[data-stream-mode]").forEach((b) => b.classList.toggle("active", b.dataset.streamMode === mode));
    const isReq = mode === "requests";
    const isSess = mode === "sessions";
    const isWf = mode === "workflows";
    if ($("requests-controls")) $("requests-controls").classList.toggle("hidden", !isReq);
    if ($("sessions-controls")) $("sessions-controls").classList.toggle("hidden", !isSess);
    if ($("workflows-controls")) $("workflows-controls").classList.toggle("hidden", !isWf);
    $("capture-list").classList.toggle("hidden", !isReq);
    if ($("session-list")) $("session-list").classList.toggle("hidden", !isSess);
    if ($("workflow-list")) $("workflow-list").classList.toggle("hidden", !isWf);
    if (isSess) refreshSessions();
    if (isWf) refreshWorkflows();
  }

  async function refreshCaptures() {
    const params = new URLSearchParams();
    if (state.candidate) params.set("candidate", state.candidate);
    if (state.statusFilter) params.set("status", state.statusFilter);
    if (state.failureType) params.set("failure_type", state.failureType);
    if (state.workflowFilter) params.set("workflow_id", state.workflowFilter);
    if (state.query) params.set("q", state.query);
    params.set("limit", "80");
    const data = await api(`/api/captures?${params.toString()}`);
    renderCaptureList(data.items || []);
  }

  let _refreshInFlight = false;
  let _refreshPending = false;
  let _refreshTimer = null;

  async function refreshAll() {
    if (_refreshInFlight) {
      _refreshPending = true;
      return;
    }
    _refreshInFlight = true;
    try {
      const params = new URLSearchParams();
      if (state.candidate) params.set("candidate", state.candidate);
      params.set("monthly_volume", String(state.monthlyVolume));
      const queriedCandidate = state.candidate;
      const summary = await api(`/api/summary?${params.toString()}`);
      renderSummary(summary);
      if (state.candidate && state.candidate !== queriedCandidate && summary.active_candidate !== state.candidate) {
        const retryParams = new URLSearchParams();
        retryParams.set("candidate", state.candidate);
        retryParams.set("monthly_volume", String(state.monthlyVolume));
        renderSummary(await api(`/api/summary?${retryParams.toString()}`));
      }
      await Promise.allSettled([refreshCaptures(), refreshSessions(), refreshWorkflows()]);
      if (state.selectedId) {
        try {
          const d = await api(`/api/captures/${encodeURIComponent(state.selectedId)}`);
          renderDetail(d);
        } catch {}
      }
    } catch (err) {
      console.warn("QuantServe Studio refresh failed:", err);
    } finally {
      _refreshInFlight = false;
      if (_refreshPending) {
        _refreshPending = false;
        scheduleRefresh(150);
      }
    }
  }

  function scheduleRefresh(delayMs = 150) {
    if (_refreshTimer !== null) return;
    _refreshTimer = setTimeout(() => {
      _refreshTimer = null;
      refreshAll();
    }, delayMs);
  }

  async function setVerdict(verdict) {
    if (!state.selectedId) return;
    if (verdict !== "clear" && !state.canGradeSelected) {
      showToast("Cannot grade a queued, untested, or no-output row");
      return;
    }
    try {
      await api(`/api/captures/${encodeURIComponent(state.selectedId)}/verdict`, {
        method: "POST",
        body: JSON.stringify({ candidate: state.candidate || null, verdict }),
      });
      showToast(verdict === "clear" ? "Cleared manual verdict" : `Marked as ${verdict}`);
      await refreshAll();
    } catch (e) {
      showToast(e.message);
    }
  }

  function switchMobilePane(pane) {
    state.activeMobilePane = pane;
    document.querySelectorAll(".mobile-tab").forEach((t) => t.classList.toggle("active", t.dataset.pane === pane));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active-pane", p.dataset.pane === pane));
  }

  function lookupCatalogPrice(modelName) {
    const low = (modelName || "").trim().toLowerCase();
    if (!low) return null;
    const keys = Object.keys(state.pricingCatalog || {}).sort((a, b) => b.length - a.length);
    for (const k of keys) {
      if (low.includes(k)) return state.pricingCatalog[k];
    }
    return null;
  }

  function populatePresetSelects(presets) {
    state.presets = presets || [];
    for (const id of ["cfg-p-preset", "cfg-c-preset"]) {
      const sel = $(id);
      if (!sel) continue;
      const placeholder = id === "cfg-p-preset"
        ? "Choose a preset (OpenAI, Anthropic, DeepSeek…)"
        : "Choose a preset (Ollama, llama.cpp, DeepSeek…)";
      sel.innerHTML = `<option value="">${placeholder}</option>` + state.presets.map((p, idx) =>
        `<option value="${idx}">${esc(p.name)}</option>`
      ).join("");
    }
  }

  function shortPresetName(name, models = []) {
    if (!name) return "";
    if (/llama-swap/i.test(name) && models.length > 1) return "llama-swap";
    return name.replace(/\s*\(Local\)\s*$/i, "").replace(/\s*\/\s*llama-swap/i, "").trim();
  }

  function renderModelChips(side, models, activeModel, providerHint = "") {
    const pref = side === "primary" ? "cfg-p" : "cfg-c";
    const box = $(`${pref}-model-chips`);
    const dl = $(`${pref}-models`);
    const list = (models || []).filter(Boolean);
    if (dl) {
      dl.innerHTML = list.map((m) => `<option value="${esc(m)}"></option>`).join("");
    }
    if (!box) return;
    if (!list.length) {
      box.innerHTML = "";
      box.classList.add("hidden");
      return;
    }
    const visible = list.slice(0, 12);
    const extra = list.length > visible.length ? `<span class="mono-muted">+${list.length - visible.length} more</span>` : "";
    box.innerHTML = visible.map((m) =>
      `<button type="button" class="model-chip${m === activeModel ? " active" : ""}" data-pick-model="${esc(m)}">${esc(m)}</button>`
    ).join("") + extra;
    box.classList.remove("hidden");
    box.querySelectorAll("[data-pick-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chosen = btn.dataset.pickModel;
        $(`${pref}-model`).value = chosen;
        $(`${pref}-model`).dispatchEvent(new Event("input", { bubbles: true }));
        box.querySelectorAll(".model-chip").forEach((b) => b.classList.toggle("active", b.dataset.pickModel === chosen));
        if (providerHint) {
          const curLbl = $(`${pref}-label`).value.trim();
          if (!curLbl || curLbl.includes("(")) {
            $(`${pref}-label`).value = `${shortPresetName(providerHint, list)} (${chosen})`;
          }
        }
        showToast(`Selected model ${chosen}`);
      });
    });
  }

  function applyPreset(side, idxRaw) {
    if (idxRaw === "") return;
    const preset = state.presets[Number(idxRaw)];
    if (!preset) return;
    const pref = side === "primary" ? "cfg-p" : "cfg-c";
    const prevUrl = $(`${pref}-url`).value.trim().replace(/\/+$/, "");
    const prevModel = $(`${pref}-model`).value.trim();
    const nextUrl = (preset.base_url || "").trim().replace(/\/+$/, "");
    const isLocal = !preset.api_key_env && /^https?:\/\/(127\.0\.0\.1|localhost)/i.test(nextUrl);

    $(`${pref}-url`).value = preset.base_url || "";
    $(`${pref}-env`).value = preset.api_key_env || "";
    const keepPrevLocal = isLocal && prevModel && prevModel !== "local-model" && prevUrl === nextUrl;
    const initialModel = keepPrevLocal ? prevModel : (preset.default_model && preset.default_model !== "local-model" ? preset.default_model : (prevModel || ""));
    $(`${pref}-model`).value = initialModel;
    const baseName = shortPresetName(preset.name);
    const lblEl = $(`${pref}-label`);
    lblEl.value = initialModel ? `${baseName} (${initialModel})` : baseName;
    lblEl.dataset.autoLabel = "1";
    lblEl.dataset.providerPrefix = baseName;
    const inEl = $(`${pref}-in-price`);
    const outEl = $(`${pref}-out-price`);
    if (isLocal) {
      inEl.value = "0";
      outEl.value = "0";
      inEl.dataset.autoPrice = "1";
      outEl.dataset.autoPrice = "1";
    } else {
      const rates = lookupCatalogPrice(initialModel || "");
      inEl.value = rates ? rates[0] : "";
      outEl.value = rates ? rates[1] : "";
      inEl.dataset.autoPrice = "1";
      outEl.dataset.autoPrice = "1";
    }
    if (side === "candidate") {
      _syncActiveCandFromForm();
      _renderCfgCandidateTabs();
    }
    showToast(`Applied ${preset.name} preset — checking /v1/models…`);
    // Immediately query /v1/models so local servers (e.g. llama-swap) and configured cloud providers
    // populate the model dropdown & chips right away without overwriting real detected models.
    testEndpointConnection(side, {
      autoPickModel: isLocal || !initialModel,
      preferredModel: keepPrevLocal ? prevModel : initialModel,
      presetName: preset.name,
    });
  }

  async function testEndpointConnection(side, opts = {}) {
    const pref = side === "primary" ? "cfg-p" : "cfg-c";
    const statusEl = $(side === "primary" ? "test-primary-status" : "test-candidate-status");
    statusEl.textContent = "Testing…";
    statusEl.className = "conn-status";
    try {
      const res = await api("/api/test-connection", {
        method: "POST",
        body: JSON.stringify({
          base_url: $(`${pref}-url`).value.trim(),
          model: $(`${pref}-model`).value.trim(),
          api_key_env: $(`${pref}-env`).value.trim(),
        }),
      });
      const models = res.models || [];
      let activeModel = $(`${pref}-model`).value.trim();
      let modelFound = res.model_found;

      if (res.ok && opts.autoPickModel && models.length) {
        const prefM = opts.preferredModel || activeModel;
        const chosen = (prefM && models.includes(prefM)) ? prefM : models[0];
        activeModel = chosen;
        modelFound = true;
        $(`${pref}-model`).value = chosen;
        const pName = shortPresetName(opts.presetName || $(`${pref}-label`).value.replace(/\s*\([^)]*\)\s*$/, ""), models);
        if (pName) $(`${pref}-label`).value = `${pName} (${chosen})`;
      }

      renderModelChips(side, models, activeModel, opts.presetName || "");

      if (res.catalog_prices && !$(`${pref}-in-price`).value && !$(`${pref}-out-price`).value) {
        $(`${pref}-in-price`).value = res.catalog_prices[0];
        $(`${pref}-out-price`).value = res.catalog_prices[1];
      }
      if (res.ok) {
        const mNote = modelFound === false
          ? (models.length ? ` · ⚠ '${activeModel || "model"}' not in /v1/models — click one below` : " · ⚠ model not in /v1/models")
          : (models.length ? ` · ${models.length} model(s): ${models.slice(0, 4).join(", ")}${models.length > 4 ? "…" : ""}` : "");
        const kNote = res.env_var ? ` · ${res.env_var} set` : (res.is_local ? " · local ($0)" : "");
        statusEl.textContent = `✓ Connected${mNote}${kNote}`;
        statusEl.className = "conn-status " + (modelFound === false ? "accent-amber" : "accent-green");
      } else {
        statusEl.textContent = `✗ ${res.error || "Check URL / API key"}`;
        statusEl.className = "conn-status accent-red";
      }
    } catch (e) {
      statusEl.textContent = `✗ ${e.message}`;
      statusEl.className = "conn-status accent-red";
    }
  }

  // Multi-Candidate Config Editor State (QA-74: preserve full Primary & Candidate objects)
  let _cfgPrimary = {};
  let _cfgCandidates = [];
  let _cfgActiveCandIdx = 0;

  function _readCandidateForm() {
    const parseOptNum = (id) => {
      const el = $(id);
      if (!el || el.value === "" || el.value === null) return null;
      const n = Number(el.value);
      return Number.isFinite(n) && n >= 0 ? n : null;
    };
    const existing = _cfgCandidates[_cfgActiveCandIdx] || {};
    return {
      ...existing,
      label: $("cfg-c-label").value.trim() || `Candidate ${_cfgActiveCandIdx + 1}`,
      base_url: $("cfg-c-url").value.trim(),
      model: $("cfg-c-model").value.trim(),
      api_key_env: $("cfg-c-env").value.trim(),
      input_price_per_1m: parseOptNum("cfg-c-in-price"),
      output_price_per_1m: parseOptNum("cfg-c-out-price"),
      max_concurrency: $("cfg-c-concurrency") && $("cfg-c-concurrency").value ? Number($("cfg-c-concurrency").value) : null,
    };
  }

  function _syncActiveCandFromForm() {
    if (_cfgCandidates.length && _cfgActiveCandIdx >= 0 && _cfgActiveCandIdx < _cfgCandidates.length) {
      _cfgCandidates[_cfgActiveCandIdx] = _readCandidateForm();
    }
  }

  function _updateCanaryHint() {
    const hintEl = $("cfg-canary-hint");
    if (!hintEl) return;
    const w = Math.max(0, Math.min(1, Number($("cfg-canary")?.value || 0)));
    const pct = Math.round(w * 100);
    const first = _cfgCandidates[0] || {};
    const firstName = (first.label || first.model || "Model 1").trim();
    if (w > 0) {
      hintEl.className = "cfg-canary-hint live";
      hintEl.textContent = `Live Canary traffic (${pct}%) routes ONLY to Model #1 (${firstName}). Removing or replacing Model #1 resets Canary to 0% for safety.`;
    } else {
      hintEl.className = "cfg-canary-hint";
      hintEl.textContent = `Model #1 (${firstName}) is the Live Canary target (currently 0%). All models run in Shadow mode.`;
    }
  }

  function _loadCandidateIntoForm(idx) {
    _cfgActiveCandIdx = Math.max(0, Math.min(idx, Math.max(0, _cfgCandidates.length - 1)));
    const c = _cfgCandidates[_cfgActiveCandIdx] || {};
    if ($("cfg-c-preset")) $("cfg-c-preset").value = "";
    if ($("test-candidate-status")) $("test-candidate-status").textContent = "";
    renderModelChips("candidate", [], "");
    $("cfg-c-label").value = c.label || "";
    $("cfg-c-url").value = c.base_url || "";
    $("cfg-c-model").value = c.model || "";
    $("cfg-c-env").value = c.api_key_env || "";
    const cLocal = /^https?:\/\/(127\.0\.0\.1|localhost)/i.test(c.base_url || "");
    const cCat = cLocal ? [0, 0] : lookupCatalogPrice(c.model || "");
    $("cfg-c-in-price").value = c.input_price_per_1m ?? (cCat ? cCat[0] : "");
    $("cfg-c-out-price").value = c.output_price_per_1m ?? (cCat ? cCat[1] : "");
    $("cfg-c-label").dataset.autoLabel = (!c.label || /\([^)]+\)\s*$/.test(c.label)) ? "1" : "0";
    $("cfg-c-label").dataset.providerPrefix = (c.label || "Candidate").replace(/\s*\([^)]*\)\s*$/, "").trim();
    $("cfg-c-in-price").dataset.autoPrice = c.input_price_per_1m == null ? "1" : "0";
    $("cfg-c-out-price").dataset.autoPrice = c.output_price_per_1m == null ? "1" : "0";
    if ($("cfg-c-concurrency")) $("cfg-c-concurrency").value = c.max_concurrency ?? "";
    _renderCfgCandidateTabs();
  }

  function _renderCfgCandidateTabs() {
    const tabsEl = $("cfg-cand-tabs");
    const delBtn = $("btn-cfg-del-cand");
    if (delBtn) delBtn.disabled = _cfgCandidates.length <= 1;
    if (!tabsEl) return;
    const canaryW = Math.max(0, Math.min(1, Number($("cfg-canary")?.value || 0)));
    const canaryPct = Math.round(canaryW * 100);
    tabsEl.innerHTML = _cfgCandidates.map((c, idx) => {
      const name = (c.label || c.model || `Model ${idx + 1}`).trim();
      const shortName = name.length > 20 ? `${name.slice(0, 18)}…` : name;
      const badge = idx === 0
        ? (canaryW > 0
          ? ` <span class="cand-live-badge">LIVE CANARY ${canaryPct}%</span>`
          : ` <span class="cand-live-badge idle">CANARY #1</span>`)
        : "";
      return `<button type="button" class="cand-tab-chip${idx === _cfgActiveCandIdx ? " active" : ""}" data-cand-idx="${idx}" title="${esc(name)}">${idx + 1}. ${esc(shortName)}${badge}</button>`;
    }).join("");
    tabsEl.querySelectorAll("[data-cand-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextIdx = Number(btn.dataset.candIdx);
        if (nextIdx === _cfgActiveCandIdx) return;
        _syncActiveCandFromForm();
        _loadCandidateIntoForm(nextIdx);
      });
    });
    _updateCanaryHint();
  }

  async function openConfigModal() {
    $("modal-config").classList.remove("hidden");
    if ($("test-primary-status")) $("test-primary-status").textContent = "";
    if ($("test-candidate-status")) $("test-candidate-status").textContent = "";
    renderModelChips("primary", [], "");
    renderModelChips("candidate", [], "");
    try {
      const { config, presets, pricing_catalog } = await api("/api/config");
      state.pricingCatalog = pricing_catalog || {};
      populatePresetSelects(presets || []);
      _cfgPrimary = { ...(config.primary || {}) };
      $("cfg-p-label").value = config.primary.label || "";
      $("cfg-p-url").value = config.primary.base_url || "";
      $("cfg-p-model").value = config.primary.model || "";
      $("cfg-p-env").value = config.primary.api_key_env || "";
      const pCat = lookupCatalogPrice(config.primary.model);
      $("cfg-p-in-price").value = config.primary.input_price_per_1m ?? (pCat ? pCat[0] : "");
      $("cfg-p-out-price").value = config.primary.output_price_per_1m ?? (pCat ? pCat[1] : "");
      $("cfg-p-label").dataset.autoLabel = /\([^)]+\)\s*$/.test(config.primary.label || "") ? "1" : "0";
      $("cfg-p-label").dataset.providerPrefix = (config.primary.label || "Primary").replace(/\s*\([^)]*\)\s*$/, "").trim();
      $("cfg-p-in-price").dataset.autoPrice = config.primary.input_price_per_1m == null ? "1" : "0";
      $("cfg-p-out-price").dataset.autoPrice = config.primary.output_price_per_1m == null ? "1" : "0";
      // Set canary value BEFORE rendering candidate tabs so LIVE CANARY badge renders accurately
      $("cfg-canary").value = config.canary_weight ?? 0;
      _cfgCandidates = (config.candidates && config.candidates.length)
        ? config.candidates.map((c) => ({ ...c, _orig_label: c.label }))
        : [{ label: "Candidate (Local Ollama)", base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5:14b", api_key_env: "" }];
      _loadCandidateIntoForm(0);
      $("cfg-sample").value = config.sample_rate;
      if ($("cfg-timeout")) $("cfg-timeout").value = config.candidate_timeout_s ?? 120;
      if ($("cfg-canary-sticky")) $("cfg-canary-sticky").checked = config.canary_sticky_sessions !== false;
      if ($("cfg-canary-compare")) $("cfg-canary-compare").value = config.canary_comparison_sample_rate ?? 0;
      $("cfg-spend").value = config.max_daily_spend_usd;
      $("cfg-fallback").checked = config.canary_fallback_to_primary !== false;
      $("cfg-cache").checked = !!config.use_cache;
      $("cfg-pii").checked = !!config.redact_pii;
      $("cfg-auto-cache").checked = config.auto_prompt_cache !== false;
      $("cfg-loop-guard").value = config.loop_guard_max_identical ?? 3;
      $("cfg-primary-ttl").value = config.primary_cache_ttl_s ?? 0;
      $("cfg-aux-offload").checked = !!config.offload_auxiliary;
      $("cfg-quota-fallback").checked = !!config.quota_fallback_to_candidate;
    } catch (e) {
      showToast(e.message);
    }
  }

  async function scanLocalServers() {
    const el = $("discovered-list");
    el.textContent = "Scanning localhost ports (Ollama, vLLM, SGLang, llama.cpp / llama-swap)…";
    try {
      const { servers } = await api("/api/discover");
      if (!servers.length) {
        el.textContent = "No running local servers found. Start Ollama, vLLM, SGLang, or llama.cpp and click Scan Now.";
        return;
      }
      // Show a clickable chip for EVERY model exposed by each server (not just index 0!)
      const chips = [];
      const allModels = [];
      for (const srv of servers) {
        const models = (srv.models && srv.models.length) ? srv.models : ["local-model"];
        for (const m of models) {
          allModels.push(m);
          chips.push(`<button type="button" class="discover-chip" data-url="${esc(srv.base_url)}" data-model="${esc(m)}" data-name="${esc(srv.name)}">${esc(srv.name)}: ${esc(m)}</button>`);
        }
      }
      const dl = $("cfg-c-models");
      if (dl) {
        dl.innerHTML = [...new Set(allModels)].map((m) => `<option value="${esc(m)}"></option>`).join("");
      }
      el.innerHTML = chips.join("");
      el.querySelectorAll(".discover-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          $("cfg-c-label").value = `${chip.dataset.name} (${chip.dataset.model})`;
          $("cfg-c-url").value = chip.dataset.url;
          $("cfg-c-model").value = chip.dataset.model;
          $("cfg-c-env").value = "";
          $("cfg-c-in-price").value = "0";
          $("cfg-c-out-price").value = "0";
          _syncActiveCandFromForm();
          _renderCfgCandidateTabs();
          showToast(`Selected ${chip.dataset.name}: ${chip.dataset.model} as Candidate`);
        });
      });
    } catch (e) {
      el.textContent = e.message;
    }
  }

  async function loadDemo() {
    if (state.summary && (state.summary.total_captures || 0) > 0) {
      if (!window.confirm("Load 16 demo captures into the current database? (Your real captures will stay alongside them.)")) {
        return;
      }
    }
    try {
      const res = await api("/api/demo", { method: "POST" });
      state.candidate = "";
      state.selectedId = null;
      state.failureType = "";
      state.statusFilter = "all";
      showToast(`Loaded ${res.loaded_captures} demo captures across ${res.candidates.length} candidates`);
      await refreshAll();
    } catch (e) {
      showToast(e.message);
    }
  }

  // Event Bindings
  $("btn-demo").addEventListener("click", loadDemo);
  $("empty-load-demo").addEventListener("click", loadDemo);

  $("copy-proxy-btn").addEventListener("click", () => {
    navigator.clipboard?.writeText(state.proxyUrl);
    showToast(`Copied ${state.proxyUrl}`);
  });
  $("copy-snippet-btn").addEventListener("click", () => {
    navigator.clipboard?.writeText($("snippet-box").textContent);
    showToast("Copied integration snippet");
  });

  document.querySelectorAll(".snip-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".snip-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      updateSnippets();
    });
  });

  $("candidate-select").addEventListener("change", (e) => {
    state.candidate = e.target.value;
    state.failureType = "";
    refreshAll();
  });

  $("volume-slider").addEventListener("input", (e) => {
    state.monthlyVolume = Number(e.target.value);
    $("volume-label").textContent = fmtVol(state.monthlyVolume);
    clearTimeout($("volume-slider")._t);
    $("volume-slider")._t = setTimeout(refreshAll, 120);
  });

  $("search-input").addEventListener("input", (e) => {
    state.query = e.target.value;
    clearTimeout($("search-input")._t);
    $("search-input")._t = setTimeout(refreshCaptures, 120);
  });

  document.querySelectorAll("[data-stream-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setStreamMode(btn.dataset.streamMode));
  });

  if ($("btn-open-workflows")) {
    $("btn-open-workflows").addEventListener("click", () => {
      setStreamMode("workflows");
      switchMobilePane("stream");
    });
  }
  if ($("btn-offload-ready-workflows")) {
    $("btn-offload-ready-workflows").addEventListener("click", async () => {
      try {
        const res = await api("/api/workflows/split", {
          method: "POST",
          body: JSON.stringify({
            action: "offload_ready",
            candidate: state.candidate || null,
            monthly_volume: state.monthlyVolume,
          }),
        });
        showToast(`Offloaded ${res.offloaded_count} verified workflow(s) — saving ${fmtUsd(res.offloaded_monthly_savings_usd)}/mo`);
        await refreshAll();
      } catch (err) { showToast(err.message); }
    });
  }
  if ($("btn-disable-all-workflows")) {
    $("btn-disable-all-workflows").addEventListener("click", async () => {
      try {
        await api("/api/workflows/split", {
          method: "POST",
          body: JSON.stringify({ action: "disable_all", candidate: state.candidate || null }),
        });
        showToast("Disabled Verified Workflow Split — all traffic routed to Primary");
        await refreshAll();
      } catch (err) { showToast(err.message); }
    });
  }

  if ($("chk-show-single-sessions")) {
    $("chk-show-single-sessions").addEventListener("change", (e) => {
      state.showSingleSessions = !!e.target.checked;
      renderSessions(state.sessions);
    });
  }

  document.querySelectorAll(".filter-pills .pill").forEach((p) => {
    p.addEventListener("click", () => {
      document.querySelectorAll(".filter-pills .pill").forEach((x) => x.classList.remove("active"));
      p.classList.add("active");
      state.statusFilter = p.dataset.status;
      refreshCaptures();
    });
  });

  document.querySelectorAll(".toggle-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".toggle-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.view;
      if (state.selectedDetail) renderDetail(state.selectedDetail);
    });
  });

  document.querySelectorAll(".mobile-tab").forEach((t) => {
    t.addEventListener("click", () => switchMobilePane(t.dataset.pane));
  });

  $("btn-mark-acceptable").addEventListener("click", () => setVerdict("acceptable"));
  $("btn-mark-regression").addEventListener("click", () => setVerdict("regression"));
  $("btn-mark-clear").addEventListener("click", () => setVerdict("clear"));

  $("btn-config").addEventListener("click", openConfigModal);
  if ($("btn-down-configure")) $("btn-down-configure").addEventListener("click", openConfigModal);
  $("btn-discover").addEventListener("click", scanLocalServers);
  if ($("cfg-p-preset")) $("cfg-p-preset").addEventListener("change", (e) => applyPreset("primary", e.target.value));
  if ($("cfg-c-preset")) $("cfg-c-preset").addEventListener("change", (e) => applyPreset("candidate", e.target.value));
  for (const side of ["primary", "candidate"]) {
    const pref = side === "primary" ? "cfg-p" : "cfg-c";
    const lblEl = $(`${pref}-label`);
    const modEl = $(`${pref}-model`);
    const inEl = $(`${pref}-in-price`);
    const outEl = $(`${pref}-out-price`);
    if (lblEl) lblEl.addEventListener("input", () => { lblEl.dataset.autoLabel = "0"; });
    if (inEl) inEl.addEventListener("input", () => { inEl.dataset.autoPrice = "0"; });
    if (outEl) outEl.addEventListener("input", () => { outEl.dataset.autoPrice = "0"; });
    if (modEl) {
      modEl.addEventListener("input", () => {
        const m = modEl.value.trim();
        if (lblEl && lblEl.dataset.autoLabel === "1") {
          const prefix = lblEl.dataset.providerPrefix || lblEl.value.replace(/\s*\([^)]*\)\s*$/, "").trim() || (side === "primary" ? "Primary" : "Candidate");
          lblEl.value = m ? `${prefix} (${m})` : prefix;
        }
        const urlVal = ($(`${pref}-url`)?.value || "").trim();
        const isLocal = /^https?:\/\/(127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])/i.test(urlVal);
        if (!isLocal && inEl && outEl && inEl.dataset.autoPrice === "1" && outEl.dataset.autoPrice === "1") {
          const rates = lookupCatalogPrice(m);
          inEl.value = rates ? rates[0] : "";
          outEl.value = rates ? rates[1] : "";
        }
      });
    }
  }
  if ($("btn-test-primary")) $("btn-test-primary").addEventListener("click", () => testEndpointConnection("primary"));
  if ($("btn-test-candidate")) $("btn-test-candidate").addEventListener("click", () => testEndpointConnection("candidate"));
  const parseOptFloat = (id) => {
    const el = $(id);
    if (!el || el.value === "" || el.value === null) return null;
    const n = Number(el.value);
    return Number.isFinite(n) && n >= 0 ? n : null;
  };
  if ($("btn-cfg-add-cand")) {
    $("btn-cfg-add-cand").addEventListener("click", () => {
      _syncActiveCandFromForm();
      _cfgCandidates.push({
        label: `Candidate ${_cfgCandidates.length + 1}`,
        base_url: "",
        model: "",
        api_key_env: "",
        input_price_per_1m: null,
        output_price_per_1m: null,
        max_concurrency: null,
      });
      _loadCandidateIntoForm(_cfgCandidates.length - 1);
      if ($("cfg-c-preset")) $("cfg-c-preset").focus();
      showToast(`Added Candidate #${_cfgCandidates.length} — pick a preset or enter endpoint details`);
    });
  }
  if ($("btn-cfg-del-cand")) {
    $("btn-cfg-del-cand").addEventListener("click", () => {
      if (_cfgCandidates.length <= 1) return;
      const removed = _cfgCandidates[_cfgActiveCandIdx] || {};
      const wasLiveCanary = _cfgActiveCandIdx === 0 && Number($("cfg-canary")?.value || 0) > 0;
      _cfgCandidates.splice(_cfgActiveCandIdx, 1);
      if (wasLiveCanary && $("cfg-canary")) {
        $("cfg-canary").value = 0;
      }
      _loadCandidateIntoForm(Math.max(0, _cfgActiveCandIdx - 1));
      showToast(
        wasLiveCanary
          ? `Removed live canary model '${removed.label || "Model 1"}' — Canary Live Split reset to 0% for safety`
          : `Removed candidate '${removed.label || "Model"}'`
      );
    });
  }
  if ($("cfg-canary")) {
    $("cfg-canary").addEventListener("input", () => _renderCfgCandidateTabs());
  }
  if ($("cfg-c-label")) {
    $("cfg-c-label").addEventListener("input", () => {
      if (_cfgCandidates[_cfgActiveCandIdx]) {
        _cfgCandidates[_cfgActiveCandIdx].label = $("cfg-c-label").value.trim();
        _renderCfgCandidateTabs();
      }
    });
  }

  $("btn-save-config").addEventListener("click", async () => {
    try {
      _syncActiveCandFromForm();
      const pLabel = $("cfg-p-label").value.trim() || "Primary";
      const validCands = _cfgCandidates
        .filter((c) => (c.base_url || "").trim() && (c.model || "").trim())
        .map((c, idx) => {
          const { bridge: _omitBridge, ...rest } = c;
          return {
            ...rest,
            label: (c.label || "").trim() || `Candidate ${idx + 1}`,
            base_url: (c.base_url || "").trim(),
            model: (c.model || "").trim(),
            api_key_env: (c.api_key_env || "").trim(),
            input_price_per_1m: c.input_price_per_1m,
            output_price_per_1m: c.output_price_per_1m,
            max_concurrency: c.max_concurrency,
          };
        });
      if (!validCands.length) {
        showToast("Configure at least one candidate with a Base URL and Model ID.");
        return;
      }
      // QA-74: Reject duplicate candidate labels before saving
      const seenLabels = new Set();
      for (const vc of validCands) {
        const key = vc.label.toLowerCase();
        if (seenLabels.has(key)) {
          showToast(`Duplicate candidate label "${vc.label}" — give each candidate a unique label.`);
          return;
        }
        seenLabels.add(key);
      }
      const saveRes = await api("/api/config", {
        method: "POST",
        body: JSON.stringify({
          primary: {
            ..._cfgPrimary,
            label: pLabel,
            base_url: $("cfg-p-url").value.trim(),
            model: $("cfg-p-model").value.trim(),
            api_key_env: $("cfg-p-env").value.trim(),
            input_price_per_1m: parseOptFloat("cfg-p-in-price"),
            output_price_per_1m: parseOptFloat("cfg-p-out-price"),
          },
          candidates: validCands,
          sample_rate: Number($("cfg-sample").value),
          candidate_timeout_s: $("cfg-timeout") && $("cfg-timeout").value ? Number($("cfg-timeout").value) : 120,
          canary_weight: Number($("cfg-canary").value),
          canary_sticky_sessions: $("cfg-canary-sticky") ? $("cfg-canary-sticky").checked : true,
          canary_comparison_sample_rate: $("cfg-canary-compare") ? Number($("cfg-canary-compare").value || 0) : 0,
          canary_fallback_to_primary: $("cfg-fallback").checked,
          max_daily_spend_usd: Number($("cfg-spend").value),
          use_cache: $("cfg-cache").checked,
          redact_pii: $("cfg-pii").checked,
          auto_prompt_cache: $("cfg-auto-cache").checked,
          loop_guard_max_identical: Math.max(0, Number($("cfg-loop-guard").value || 0)),
          primary_cache_ttl_s: Math.max(0, Number($("cfg-primary-ttl").value || 0)),
          offload_auxiliary: $("cfg-aux-offload").checked,
          quota_fallback_to_candidate: $("cfg-quota-fallback").checked,
          save_yaml: true,
        }),
      });
      $("modal-config").classList.add("hidden");
      showToast(
        saveRes && saveRes.canary_reset_reason
          ? saveRes.canary_reset_reason
          : `Saved: ${pLabel} → ${validCands.length} candidate${validCands.length === 1 ? "" : "s"}`
      );
      await refreshAll();
    } catch (e) {
      showToast(e.message);
    }
  });

  // Model Leaderboard Modal (QA-75 fair ranking & overlap + QA-77 unknown pricing)
  async function loadLeaderboard() {
    const tbody = $("lb-tbody");
    const metaEl = $("lb-meta");
    const emptyEl = $("lb-empty");
    const overlapEl = $("lb-overlap-banner");
    if (!tbody) return;
    tbody.innerHTML = `<tr><td colspan="8" class="mono-muted" style="text-align:center; padding:18px;">Loading model leaderboard…</td></tr>`;
    if (overlapEl) overlapEl.classList.add("hidden");
    try {
      const res = await api(`/api/leaderboard?monthly_volume=${state.monthlyVolume}`);
      const models = res.models || [];
      if (metaEl) {
        metaEl.textContent = `Primary: ${res.primary_label || res.primary_model} · ${models.length} model(s) · ${res.total_captures || 0} capture(s) · ${fmtVol(res.monthly_request_volume || state.monthlyVolume)}`;
      }
      if (overlapEl) {
        if (res.different_request_sets) {
          overlapEl.textContent = res.common_captures_count > 0
            ? `Models were tested on different request sets (${res.common_captures_count} shared request(s) out of ${res.union_captures_count}). Ranked by 95% confidence lower bound — click "Test on same" to run an apples-to-apples comparison.`
            : `Models were tested on different, non-overlapping requests (${res.union_captures_count} total). Low-sample models are ranked lower — click "Test on same" to evaluate on the same requests.`;
          overlapEl.classList.remove("hidden");
        } else {
          overlapEl.classList.add("hidden");
        }
      }
      if (!models.length) {
        tbody.innerHTML = "";
        if (emptyEl) emptyEl.classList.remove("hidden");
        return;
      }
      if (emptyEl) emptyEl.classList.add("hidden");
      tbody.innerHTML = models.map((m) => {
        const isActive = m.label === state.candidate;
        const vCls = m.verdict === "READY_TO_SWITCH" ? "ok" : (m.verdict === "DO_NOT_SWITCH" ? "bad" : (m.verdict === "NO_DATA" ? "neutral" : "warn"));
        const tags = [];
        if (m.is_self_baseline) tags.push(`<span class="lb-tag aa">A/A CEILING</span>`);
        if (m.low_sample && !m.is_self_baseline) tags.push(`<span class="lb-tag warn">LOW SAMPLE</span>`);
        if (!m.is_self_baseline && m.ungraded_text > 0 && m.ungraded_text === m.matched) tags.push(`<span class="lb-tag warn">UNGRADED TEXT</span>`);
        if (m.is_local) tags.push(`<span class="lb-tag local">LOCAL $0</span>`);
        if (m.bridge_enabled) tags.push(`<span class="lb-tag bridge">BRIDGE ON</span>`);

        let extraParityNote = "";
        if (!m.is_self_baseline && m.compared > 0) {
          if (m.wilson_low_pct != null) {
            extraParityNote += `<div class="mono-muted" style="font-size:10.5px;">95% CI ≥ ${Number(m.wilson_low_pct).toFixed(1)}%${m.low_sample ? ` · need ${m.min_reliable_samples || 15}+` : ""}</div>`;
          }
          if (res.different_request_sets) {
            if (m.common_compared > 0 && m.common_parity_pct != null) {
              extraParityNote += `<div class="mono-muted" style="font-size:10.5px;">Shared: <strong>${Number(m.common_parity_pct).toFixed(1)}%</strong> (${m.common_matched}/${m.common_compared})</div>`;
            } else {
              extraParityNote += `<div class="accent-amber" style="font-size:10.5px;">0 shared requests</div>`;
            }
          }
          if (m.relative_to_aa_pct != null) {
            extraParityNote += `<div class="mono-muted" style="font-size:10.5px;">${Math.round(m.relative_to_aa_pct)}% of A/A ceiling</div>`;
          }
        }
        const parityStr = m.compared > 0
          ? `<div class="lb-parity-val"><strong>${Number(m.parity_pct).toFixed(1)}%</strong> <span class="mono-muted">(${m.matched}/${m.compared})</span></div>`
            + `<div class="lb-bar"><div class="lb-bar-fill ${vCls}" style="width:${Math.min(100, Math.max(2, m.parity_pct))}%"></div></div>`
            + extraParityNote
          : `<span class="mono-muted">Not tested</span>`;
        const latStr = m.candidate_p95_ms
          ? `<div>${Math.round(m.candidate_p95_ms)} ms</div><div class="mono-muted" style="font-size:10.5px;">${esc(m.latency_summary || "")}</div>`
          : `<span class="mono-muted">—</span>`;
        let savStr = `<span class="mono-muted">—</span>`;
        if (m.compared > 0 && m.primary_pricing_unknown) {
          const pMod = m.observed_primary_model || res.primary_model || "primary";
          savStr = `<div class="accent-amber" style="font-size:11.5px;"><strong>Savings unknown</strong></div><div class="mono-muted" style="font-size:10.5px;">set a price for ${esc(pMod)}</div>`;
        } else if (m.compared > 0) {
          savStr = `<div class="${m.est_monthly_savings_usd > 0 ? "accent-green" : ""}"><strong>${m.est_monthly_savings_usd >= 0 ? "Save " : "+"}${fmtUsd(Math.abs(m.est_monthly_savings_usd))}/mo</strong></div>`
            + (m.savings_pct ? `<div class="mono-muted" style="font-size:10.5px;">${Math.abs(m.savings_pct)}% ${m.savings_pct > 0 ? "cheaper" : "more"}</div>` : "");
        }
        const si = m.structural_issues || { json_failures: 0, tool_failures: 0 };
        const structStr = m.compared > 0
          ? `<span class="${si.json_failures > 0 ? "accent-red" : "accent-green"}">JSON:${si.json_failures}</span> · <span class="${si.tool_failures > 0 ? "accent-red" : "accent-green"}">Tools:${si.tool_failures}</span>`
          : `<span class="mono-muted">—</span>`;
        const wfStr = m.ready_workflows > 0 || m.offloaded_workflows > 0
          ? `<div class="accent-green"><strong>${m.offloaded_workflows > 0 ? `${m.offloaded_workflows} offloaded` : `${m.ready_workflows} ready`}</strong></div><div class="mono-muted" style="font-size:10.5px;">${m.primary_pricing_unknown ? "pricing unknown" : `${fmtUsd(m.ready_monthly_savings_usd)}/mo`}</div>`
          : `<span class="mono-muted">0 ready</span>`;
        const replaySameBtn = (!m.is_self_baseline && m.is_configured && m.missing_captures_count > 0)
          ? `<button type="button" class="btn btn-sm btn-ghost lb-replay-same-btn" data-lb-cand="${esc(m.label)}" data-lb-local="${m.is_local ? "1" : "0"}" data-lb-missing="${esc((m.missing_capture_ids || []).join(","))}" title="Replay ${m.missing_captures_count} missing request(s) on ${esc(m.label)} for an apples-to-apples comparison">Test on same ${Math.min(m.missing_captures_count, 200)}</button>`
          : "";
        return `
          <tr class="${isActive ? "lb-row-active" : ""}${m.is_self_baseline ? " lb-row-aa" : ""}">
            <td>
              <div class="lb-model-name"><strong>${esc(m.label)}</strong> ${tags.join(" ")}</div>
              <div class="mono-muted" style="font-size:11px;">${esc(m.model)}</div>
            </td>
            <td>${parityStr}</td>
            <td><span class="verdict-pill ${vCls}">${esc(String(m.verdict || "NO_DATA").replace(/_/g, " "))}</span></td>
            <td>${latStr}</td>
            <td>${savStr}</td>
            <td style="font-family:var(--mono); font-size:11.5px;">${structStr}</td>
            <td>${wfStr}</td>
            <td><div class="lb-actions-cell">${replaySameBtn}<button type="button" class="btn btn-sm ${isActive ? "btn-primary" : "btn-secondary"} lb-inspect-btn" data-lb-cand="${esc(m.label)}">${isActive ? "Active" : "Inspect →"}</button></div></td>
          </tr>`;
      }).join("");
      tbody.querySelectorAll(".lb-inspect-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          state.candidate = btn.dataset.lbCand;
          state.failureType = "";
          $("modal-leaderboard").classList.add("hidden");
          await refreshAll();
        });
      });
      tbody.querySelectorAll(".lb-replay-same-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const candLabel = btn.dataset.lbCand;
          const isLocal = btn.dataset.lbLocal === "1";
          const ids = (btn.dataset.lbMissing || "").split(",").filter(Boolean);
          if (!ids.length) return;
          if (!isLocal) {
            if (!window.confirm(`Replay ${ids.length} request(s) on cloud candidate "${candLabel}" ($0 Primary)?`)) return;
          }
          const orig = btn.textContent;
          btn.disabled = true;
          btn.textContent = "Testing…";
          try {
            await api("/api/replay", {
              method: "POST",
              body: JSON.stringify({ candidate: candLabel, capture_ids: ids }),
            });
            showToast(`Replayed ${ids.length} request(s) on ${candLabel}`);
            await loadLeaderboard();
            await refreshAll();
          } catch (e) {
            showToast(`Replay error: ${e.message}`);
            btn.disabled = false;
            btn.textContent = orig;
          }
        });
      });
    } catch (e) {
      tbody.innerHTML = `<tr><td colspan="8" class="accent-red" style="padding:12px;">Error: ${esc(e.message)}</td></tr>`;
    }
  }

  function openLeaderboardModal() {
    const modal = $("modal-leaderboard");
    if (!modal) return;
    modal.classList.remove("hidden");
    loadLeaderboard();
  }
  if ($("btn-leaderboard")) $("btn-leaderboard").addEventListener("click", openLeaderboardModal);
  if ($("btn-lb-refresh")) $("btn-lb-refresh").addEventListener("click", loadLeaderboard);
  if ($("btn-lb-add-models")) {
    $("btn-lb-add-models").addEventListener("click", () => {
      $("modal-leaderboard").classList.add("hidden");
      openConfigModal();
    });
  }

  // Playground
  const openPlayground = (sysText = "", userText = "") => {
    $("pg-system").value = sysText;
    $("pg-prompt").value = userText;
    $("pg-status").textContent = "";
    $("modal-playground").classList.remove("hidden");
  };
  $("btn-playground").addEventListener("click", () => openPlayground());
  $("empty-open-playground").addEventListener("click", () => openPlayground());
  $("btn-rerun-playground").addEventListener("click", () => {
    const msgs = (state.selectedDetail && state.selectedDetail.request && state.selectedDetail.request.messages) || [];
    const sysM = msgs.find((m) => m.role === "system")?.content || "";
    const usrM = [...msgs].reverse().find((m) => m.role === "user")?.content || "";
    openPlayground(sysM, usrM);
  });

  $("btn-run-playground").addEventListener("click", async () => {
    const prompt = $("pg-prompt").value.trim();
    if (!prompt) {
      $("pg-status").textContent = "Please enter a user prompt first.";
      $("pg-status").className = "status-msg accent-red";
      $("pg-prompt").focus();
      showToast("Enter a prompt first");
      return;
    }
    $("pg-status").className = "status-msg";
    $("pg-status").textContent = "Running Primary + Candidate…";
    try {
      const res = await api("/api/playground", {
        method: "POST",
        body: JSON.stringify({ system: $("pg-system").value.trim(), prompt }),
      });
      $("modal-playground").classList.add("hidden");
      state.selectedId = res.capture_id;
      showToast(`Captured ${res.capture_id}`);
      await refreshAll();
    } catch (e) {
      $("pg-status").textContent = `Error: ${e.message}`;
    }
  });

  // Upload Logs
  const openUpload = () => { $("up-status").textContent = ""; $("modal-upload").classList.remove("hidden"); };
  $("btn-upload").addEventListener("click", openUpload);
  $("empty-open-upload").addEventListener("click", openUpload);

  // Codebase Auto-Scan & Multi-Model Compare Modal (Local Folder, GitHub/Git URL, Presets & Recent Agent Sessions)
  const _scanState = {
    tab: "local",
    data: null,
    browseCurrent: "",
    browseParent: null,
    selectedTraceIds: new Set(),
    selectedTaskIds: new Set(),
    selectedCandidates: new Set(),
  };

  function fmtKb(bytes) {
    const b = Number(bytes || 0);
    if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${b} B`;
  }

  function renderScanComparisonCards(res) {
    const cmps = res.comparisons || [];
    const outEl = $("scan-compare-output");
    if (!outEl) return;
    outEl.classList.remove("hidden");
    const pErrs = res.primary_errors || [];
    const primaryBanner = pErrs.length
      ? `<div class="status-msg accent-red" style="margin-bottom:8px;">Primary failed on ${pErrs.length} task(s): ${esc(pErrs[0].error || "unreachable")}</div>`
      : "";
    outEl.innerHTML = `
      ${primaryBanner}
      <div class="scan-compare-head">
        <strong>${res.primary_captured === 0 && (res.executed_tasks || 0) > 0 && !(res.imported_trace_rows || 0) ? "Primary Failed — No Comparison Data" : "Multi-Model Comparison Complete"}</strong>
        <span class="mono-muted">${res.imported_trace_rows || 0} trace row(s) + ${res.primary_captured || 0} codebase task(s)</span>
      </div>
      <div class="scan-compare-cards">
        ${cmps.map((c) => `
          <div class="scan-cmp-card">
            <div class="scan-cmp-top">
              <strong>${esc(c.candidate)}</strong>
              <span class="verdict-pill ${c.verdict === "READY_TO_SWITCH" ? "ok" : (c.verdict === "DO_NOT_SWITCH" ? "bad" : "warn")}">${esc(String(c.verdict || "").replace(/_/g, " "))}</span>
            </div>
            <div class="scan-cmp-metrics">
              <span>Parity: <strong>${Number(c.parity_pct || 0).toFixed(1)}%</strong> (${c.matched}/${c.compared})${c.status_note ? ` <span class="mono-muted">· ${esc(c.status_note)}</span>` : ""}</span>
              <span>Savings: ${c.primary_pricing_unknown
                ? `<strong class="accent-amber">${esc(c.pricing_note || `Savings unknown: set a price for ${c.observed_primary_model || "primary"}`)}</strong>`
                : `<strong class="accent-green">${fmtUsd(c.est_monthly_savings_usd)}/mo</strong>`}</span>
              <span>Split Ready: <strong>${c.ready_workflows || 0}</strong></span>
            </div>
            <button type="button" class="btn btn-sm btn-secondary scan-inspect-cand-btn" data-cand="${esc(c.candidate)}">Inspect Side-by-Side Diffs →</button>
          </div>`).join("")}
      </div>`;
    outEl.querySelectorAll(".scan-inspect-cand-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.candidate = btn.dataset.cand;
        state.selectedId = null;
        $("modal-scan").classList.add("hidden");
        await refreshAll();
      });
    });
    outEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function switchScanTab(tab) {
    _scanState.tab = tab;
    document.querySelectorAll(".scan-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scanTab === tab);
    });
    const panels = {
      local: $("scan-panel-local"),
      url: $("scan-panel-url"),
      sessions: $("scan-panel-sessions"),
    };
    Object.entries(panels).forEach(([k, el]) => {
      if (el) el.classList.toggle("hidden", k !== tab);
    });
    if ($("scan-options-bar")) $("scan-options-bar").classList.toggle("hidden", tab === "sessions");
    if ($("scan-empty-hint") && !_scanState.data) {
      $("scan-empty-hint").classList.toggle("hidden", tab === "sessions");
    }
    if (tab === "sessions") {
      loadRecentAgentSessions();
    }
  }

  async function browseFolder(targetPath = "") {
    const browserEl = $("scan-folder-browser");
    const grid = $("browse-dir-list");
    if (!browserEl || !grid) return;
    browserEl.classList.remove("hidden");
    grid.innerHTML = `<div class="scan-empty-row">Loading directories…</div>`;
    try {
      const qs = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
      const res = await api(`/api/fs/browse${qs}`);
      _scanState.browseCurrent = res.current;
      _scanState.browseParent = res.parent;
      $("browse-current-path").textContent = res.current;
      $("btn-browse-up").disabled = !res.parent;
      $("btn-browse-select").disabled = !res.can_scan;

      const sibEl = $("browse-sibling-repos");
      if (sibEl) {
        const sibs = res.sibling_repos || [];
        if (sibs.length) {
          sibEl.classList.remove("hidden");
          sibEl.innerHTML = `<span class="mono-muted" style="font-size:11px;">Nearby repos:</span> ` +
            sibs.slice(0, 8).map((r) => `<button type="button" class="browse-sib-chip" data-path="${esc(r.path)}">📁 ${esc(r.name)}</button>`).join("");
          sibEl.querySelectorAll(".browse-sib-chip").forEach((btn) => {
            btn.addEventListener("click", () => {
              $("scan-path-input").value = btn.dataset.path;
              browserEl.classList.add("hidden");
              showToast(`Selected ${btn.textContent.trim()}`);
            });
          });
        } else {
          sibEl.classList.add("hidden");
          sibEl.innerHTML = "";
        }
      }

      const dirs = res.dirs || [];
      if (!dirs.length) {
        grid.innerHTML = `<div class="scan-empty-row">No subdirectories here. Click "Use Folder" to scan this directory.</div>`;
      } else {
        grid.innerHTML = dirs.map((d) => `
          <div class="browse-dir-item">
            <button type="button" class="browse-dir-open" data-path="${esc(d.path)}" title="Open ${esc(d.path)}">
              <span>📁 ${esc(d.name)}</span>
              ${d.is_git_repo ? `<span class="browse-git-pill">git</span>` : ""}
            </button>
            ${d.is_git_repo ? `<button type="button" class="btn btn-sm btn-ghost browse-dir-pick" data-path="${esc(d.path)}">Pick</button>` : ""}
          </div>`).join("");
        grid.querySelectorAll(".browse-dir-open").forEach((btn) => {
          btn.addEventListener("click", () => browseFolder(btn.dataset.path));
        });
        grid.querySelectorAll(".browse-dir-pick").forEach((btn) => {
          btn.addEventListener("click", () => {
            $("scan-path-input").value = btn.dataset.path;
            browserEl.classList.add("hidden");
          });
        });
      }
    } catch (e) {
      grid.innerHTML = `<div class="scan-empty-row accent-red">${esc(e.message)}</div>`;
    }
  }

  async function loadRecentAgentSessions() {
    const listEl = $("scan-recent-sessions-list");
    if (!listEl) return;
    listEl.innerHTML = `<div class="scan-empty-row">Scanning ~/.claude/projects &amp; ~/.codex/sessions…</div>`;
    try {
      const res = await api("/api/scan/recent-sessions?limit=10");
      const sessions = res.sessions || [];
      if (!sessions.length) {
        listEl.innerHTML = `<div class="scan-empty-row">No recent Claude Code or Codex sessions found on this machine.</div>`;
        return;
      }
      const fmtSessionDate = (iso) => {
        if (!iso) return "";
        try {
          const d = new Date(iso);
          if (isNaN(d.getTime())) return "";
          return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
        } catch { return ""; }
      };
      listEl.innerHTML = sessions.map((s) => {
        const candEst = Number(s.est_candidate_cost_usd || 0);
        const btnTxt = candEst > 0
          ? `$0 Primary · ~${fmtUsd(candEst)} cand`
          : (s.candidate_pricing_unknown ? "$0 Primary · cloud cand" : "Test ($0 Primary)");
        const dtStr = fmtSessionDate(s.modified_at);
        return `
        <div class="scan-session-row">
          <div class="scan-item-main">
            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
              <span class="scan-badge source-${esc(s.source)}">${esc(s.source.replace(/_/g, " "))}</span>
              <strong style="font-size:12px;">${esc(s.project_name)}</strong>
              <span class="mono-muted" style="font-size:11px;">${fmtKb(s.size_bytes)}${dtStr ? ` · ${esc(dtStr)}` : ""}</span>
            </div>
            <div class="scan-item-sub">${esc(s.preview || s.rel_path)}</div>
          </div>
          <button type="button" class="btn btn-sm btn-primary scan-import-sess-btn" data-sid="${esc(s.id)}" data-cand-est="${candEst}" data-cand-unknown="${s.candidate_pricing_unknown ? "1" : "0"}">${esc(btnTxt)}</button>
        </div>`;
      }).join("");
      listEl.querySelectorAll(".scan-import-sess-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const sid = btn.dataset.sid;
          const candEst = Number(btn.dataset.candEst || 0);
          const candUnknown = btn.dataset.candUnknown === "1";
          if (candEst > 0 || candUnknown) {
            const msg = candEst > 0
              ? `Importing this session costs $0 on Primary, and an estimated ~${fmtUsd(candEst)} to replay across configured cloud candidate(s). Continue?`
              : `Importing this session costs $0 on Primary, and will send turns to configured cloud candidate(s) with unknown pricing. Continue?`;
            if (!window.confirm(msg)) return;
          }
          const origTxt = btn.textContent;
          btn.disabled = true;
          btn.textContent = "Testing…";
          $("scan-status").className = "status-msg";
          $("scan-status").textContent = "Importing coding-agent session ($0 Primary) & replaying across candidates…";
          try {
            const runRes = await api("/api/scan/import-session", {
              method: "POST",
              body: JSON.stringify({
                session_id: sid,
                max_rows_per_trace: Math.max(0, Number($("scan-opt-max-rows")?.value || 25)),
              }),
            });
            renderScanComparisonCards(runRes);
            if (runRes.active_candidate) state.candidate = runRes.active_candidate;
            $("scan-status").textContent = `Imported ${runRes.imported_trace_rows || 0} turn(s) at $0 Primary across ${(runRes.comparisons || []).length} candidate(s).`;
            showToast(`Session imported: ${runRes.imported_trace_rows || 0} turns ($0 Primary)`);
            await refreshAll();
          } catch (e) {
            $("scan-status").className = "status-msg accent-red";
            $("scan-status").textContent = `Error: ${e.message}`;
          } finally {
            btn.disabled = false;
            btn.textContent = origTxt;
          }
        });
      });
    } catch (e) {
      listEl.innerHTML = `<div class="scan-empty-row accent-red">${esc(e.message)}</div>`;
    }
  }

  function applyScanPreset(preset) {
    const d = _scanState.data;
    if (!d) return;
    document.querySelectorAll(".scan-preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.scanPreset === preset);
    });
    const traces = d.traces || [];
    const tasks = d.tasks || [];

    _scanState.selectedTraceIds.clear();
    _scanState.selectedTaskIds.clear();

    if (preset === "all") {
      traces.forEach((t) => _scanState.selectedTraceIds.add(t.id));
      tasks.forEach((tk) => _scanState.selectedTaskIds.add(tk.id));
    } else if (preset === "traces") {
      traces.forEach((t) => _scanState.selectedTraceIds.add(t.id));
    } else if (preset === "full") {
      tasks.forEach((tk) => _scanState.selectedTaskIds.add(tk.id));
    } else if (preset === "diffs") {
      tasks.filter((tk) => tk.category === "pr_review" || tk.category === "commit_msg")
        .forEach((tk) => _scanState.selectedTaskIds.add(tk.id));
    } else if (preset === "quick") {
      // Pick up to 5 high-signal diverse tasks: schema/manifest, code audits, PR diff, agent tool
      const desiredOrder = ["schema_audit", "manifest_audit", "code_audit", "pr_review", "agent_tool", "config_audit"];
      const picked = [];
      const seen = new Set();
      for (const cat of desiredOrder) {
        const hit = tasks.find((tk) => tk.category === cat && !seen.has(tk.id));
        if (hit && picked.length < 5) {
          picked.push(hit.id);
          seen.add(hit.id);
        }
      }
      for (const tk of tasks) {
        if (picked.length >= 5) break;
        if (!seen.has(tk.id)) {
          picked.push(tk.id);
          seen.add(tk.id);
        }
      }
      picked.forEach((id) => _scanState.selectedTaskIds.add(id));
    }

    document.querySelectorAll(".scan-trace-chk").forEach((chk) => {
      chk.checked = _scanState.selectedTraceIds.has(chk.dataset.traceId);
    });
    document.querySelectorAll(".scan-task-chk").forEach((chk) => {
      chk.checked = _scanState.selectedTaskIds.has(chk.dataset.taskId);
    });
    _estimateSelectedCost();
  }

  function _estimateSelectedCost() {
    const d = _scanState.data;
    if (!d) return;
    const est = d.cost_estimate || {};
    const maxRows = Math.max(0, Number($("scan-opt-max-rows")?.value || 25));
    const selTraces = (d.traces || []).filter((t) => _scanState.selectedTraceIds.has(t.id));
    const selTasks = (d.tasks || []).filter((tk) => _scanState.selectedTaskIds.has(tk.id));

    let traceRows = 0;
    let traceIn = 0;
    let traceOut = 0;
    for (const tr of selTraces) {
      if (maxRows > 0 && tr.row_count > maxRows) {
        const ratio = maxRows / Math.max(1, tr.row_count);
        traceRows += maxRows;
        traceIn += Math.round((tr.estimated_prompt_tokens || 0) * ratio);
        traceOut += Math.round((tr.estimated_completion_tokens || 0) * ratio);
      } else {
        traceRows += tr.row_count || 0;
        traceIn += tr.estimated_prompt_tokens || 0;
        traceOut += tr.estimated_completion_tokens || 0;
      }
    }
    const taskIn = selTasks.reduce((a, t) => a + (t.estimated_prompt_tokens || 0), 0);
    const taskOut = selTasks.reduce((a, t) => a + (t.estimated_completion_tokens || 0), 0);

    const totalTaskIn = Math.max(1, est.task_prompt_tokens || 0);
    const totalTaskOut = Math.max(1, est.task_completion_tokens || 0);
    const taskRatio = (est.task_count || 0) > 0
      ? ((taskIn + taskOut) / Math.max(1, totalTaskIn + totalTaskOut))
      : 0;
    const totalTraceTok = Math.max(1, (est.trace_prompt_tokens || 0) + (est.trace_completion_tokens || 0));
    const traceRatio = (est.trace_rows || 0) > 0
      ? ((traceIn + traceOut) / totalTraceTok)
      : 0;

    const pBaseTasksUsd = Number((est.primary && est.primary.tasks_cost_usd) || 0);
    const pEstUsd = selTasks.length > 0 ? pBaseTasksUsd * taskRatio : 0;

    const candEstimates = (est.candidates || []).filter((c) => _scanState.selectedCandidates.has(c.label));
    let candEstUsd = 0;
    for (const ce of candEstimates) {
      candEstUsd += (selTraces.length > 0 ? Number(ce.traces_cost_usd || 0) * traceRatio : 0);
      candEstUsd += (selTasks.length > 0 ? Number(ce.tasks_cost_usd || 0) * taskRatio : 0);
    }

    const adHocModel = ($("scan-adhoc-model")?.value || "").trim();
    const adHocUrl = ($("scan-adhoc-url")?.value || "").trim();
    const extraCount = (adHocModel && adHocUrl) ? 1 : 0;
    const selfCount = $("scan-opt-self-aa")?.checked ? 1 : 0;
    const modelCount = _scanState.selectedCandidates.size + extraCount + selfCount;

    const costEl = $("scan-cost-bar");
    if (costEl) {
      costEl.innerHTML = `
        <div class="scan-cost-item">
          <span class="mono-muted">Selected</span>
          <strong>${selTraces.length} trace file(s) (${traceRows} rows) · ${selTasks.length} codebase task(s)</strong>
        </div>
        <div class="scan-cost-item">
          <span class="mono-muted">Est. Primary (${esc((d.primary && d.primary.model) || "primary")})</span>
          <strong class="${pEstUsd === 0 ? "accent-green" : ""}">${pEstUsd === 0 ? "$0.00 (traces only)" : `~${fmtUsd(pEstUsd)}`}</strong>
        </div>
        <div class="scan-cost-item">
          <span class="mono-muted">Est. Candidates (${modelCount} model${modelCount === 1 ? "" : "s"})</span>
          <strong>${candEstUsd === 0 ? "$0.00 (local / $0)" : `~${fmtUsd(candEstUsd)}`}</strong>
        </div>`;
    }

    const runBtn = $("btn-scan-run");
    if (runBtn) {
      const canRun = (selTraces.length > 0 || selTasks.length > 0) && modelCount > 0;
      runBtn.disabled = !canRun;
      if (selTraces.length > 0 && selTasks.length === 0) {
        runBtn.textContent = `Import ${traceRows} Trace Row(s) & Compare (${modelCount} Model${modelCount === 1 ? "" : "s"})`;
      } else {
        runBtn.textContent = `Import & Compare Selected (${selTraces.length + selTasks.length} Items · ${modelCount} Model${modelCount === 1 ? "" : "s"})`;
      }
    }
  }

  function renderScanResults(data) {
    _scanState.data = data;
    _scanState.selectedTraceIds = new Set((data.traces || []).map((t) => t.id));
    _scanState.selectedTaskIds = new Set((data.tasks || []).map((tk) => tk.id));
    _scanState.selectedCandidates = new Set((data.candidates || []).map((c) => c.label));

    $("scan-empty-hint").classList.add("hidden");
    $("scan-results").classList.remove("hidden");
    $("scan-compare-output").classList.add("hidden");
    $("scan-compare-output").innerHTML = "";
    document.querySelectorAll(".scan-preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.scanPreset === "all");
    });

    const traces = data.traces || [];
    const tasks = data.tasks || [];
    const cands = data.candidates || [];
    const srcLabel = data.source_type === "remote_url"
      ? `${data.repo_url || data.repo_slug}${data.ref ? ` @ ${data.ref}` : ""}${data.cached ? " (cached clone)" : ""}`
      : data.repo_root;

    $("scan-summary-bar").innerHTML = `
      <span><strong>${esc(data.repo_name)}</strong> <span class="mono-muted">(${esc(srcLabel)})</span></span>
      <span class="mono-muted">${data.scanned_files_count} files scanned · ${traces.length} trace/session(s) · ${tasks.length} full-scale task(s)</span>`;

    const trList = $("scan-traces-list");
    if (!traces.length) {
      trList.innerHTML = `<div class="scan-empty-row">No existing LLM traces or matching Claude Code / Codex sessions found for this repository.</div>`;
    } else {
      trList.innerHTML = traces.map((t) => `
        <label class="scan-item-row">
          <input type="checkbox" class="scan-trace-chk" data-trace-id="${esc(t.id)}" checked />
          <span class="scan-badge source-${esc(t.source)}">${esc(t.source.replace(/_/g, " "))}</span>
          <span class="scan-item-main">
            <span class="scan-item-path">${esc(t.rel_path)}</span>
            <span class="scan-item-sub">${t.row_count} rows · ${fmtKb(t.size_bytes)}${t.has_tools ? " · 🔧 tools" : ""}${t.models && t.models.length ? ` · ${esc(t.models.slice(0, 2).join(", "))}` : ""}</span>
          </span>
        </label>`).join("");
      trList.querySelectorAll(".scan-trace-chk").forEach((chk) => {
        chk.addEventListener("change", () => {
          if (chk.checked) _scanState.selectedTraceIds.add(chk.dataset.traceId);
          else _scanState.selectedTraceIds.delete(chk.dataset.traceId);
          _estimateSelectedCost();
        });
      });
    }

    const tkList = $("scan-tasks-list");
    if (!tasks.length) {
      tkList.innerHTML = `<div class="scan-empty-row">No substantial codebase files or git diffs selected.</div>`;
    } else {
      tkList.innerHTML = tasks.map((tk) => `
        <label class="scan-item-row">
          <input type="checkbox" class="scan-task-chk" data-task-id="${esc(tk.id)}" checked />
          <span class="scan-badge cat-${esc(tk.category)}">${esc(tk.category.replace(/_/g, " "))}</span>
          <span class="scan-item-main">
            <span class="scan-item-path">${esc(tk.rel_path)}</span>
            <span class="scan-item-sub">${Number(tk.char_count || 0).toLocaleString()} chars (~${fmtTok(tk.estimated_prompt_tokens)} tok) · ${esc(tk.workflow_name)}</span>
          </span>
        </label>`).join("");
      tkList.querySelectorAll(".scan-task-chk").forEach((chk) => {
        chk.addEventListener("change", () => {
          if (chk.checked) _scanState.selectedTaskIds.add(chk.dataset.taskId);
          else _scanState.selectedTaskIds.delete(chk.dataset.taskId);
          _estimateSelectedCost();
        });
      });
    }

    const cList = $("scan-candidates-list");
    if (!cands.length) {
      cList.innerHTML = `<div class="scan-empty-row">No candidate configured in quantserve.yaml — expand "+ Compare an additional model endpoint" below or open Configure.</div>`;
    } else {
      cList.innerHTML = cands.map((c) => `
        <label class="scan-cand-chip">
          <input type="checkbox" class="scan-cand-chk" data-cand-label="${esc(c.label)}" checked />
          <span><strong>${esc(c.label)}</strong> <span class="mono-muted">(${esc(c.model)})</span></span>
        </label>`).join("");
      cList.querySelectorAll(".scan-cand-chk").forEach((chk) => {
        chk.addEventListener("change", () => {
          if (chk.checked) _scanState.selectedCandidates.add(chk.dataset.candLabel);
          else _scanState.selectedCandidates.delete(chk.dataset.candLabel);
          _estimateSelectedCost();
        });
      });
    }

    _estimateSelectedCost();
  }

  async function openScanModal(initialTab = "local") {
    const modal = $("modal-scan");
    if (!modal) return;
    $("scan-status").textContent = "";
    modal.classList.remove("hidden");
    switchScanTab(initialTab);
    const pathEl = $("scan-path-input");
    if (pathEl && !pathEl.value.trim()) {
      try {
        const cfg = await api("/api/config");
        if (cfg.cwd) {
          state.serverCwd = cfg.cwd;
          pathEl.value = cfg.cwd;
        }
      } catch {}
    }
  }

  if ($("btn-scan-repo")) $("btn-scan-repo").addEventListener("click", () => openScanModal("local"));
  if ($("empty-open-scan")) $("empty-open-scan").addEventListener("click", () => openScanModal("local"));
  if ($("empty-open-scan-url")) $("empty-open-scan-url").addEventListener("click", () => openScanModal("url"));
  if ($("empty-open-scan-sessions")) $("empty-open-scan-sessions").addEventListener("click", () => openScanModal("sessions"));

  document.querySelectorAll(".scan-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchScanTab(btn.dataset.scanTab));
  });
  document.querySelectorAll(".scan-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyScanPreset(btn.dataset.scanPreset));
  });
  document.querySelectorAll(".scan-example-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      if ($("scan-url-input")) $("scan-url-input").value = btn.dataset.repoUrl;
    });
  });

  if ($("btn-scan-browse-toggle")) {
    $("btn-scan-browse-toggle").addEventListener("click", () => {
      const fb = $("scan-folder-browser");
      if (!fb) return;
      if (fb.classList.contains("hidden")) {
        browseFolder(($("scan-path-input")?.value || "").trim());
      } else {
        fb.classList.add("hidden");
      }
    });
  }
  if ($("btn-browse-up")) {
    $("btn-browse-up").addEventListener("click", () => {
      if (_scanState.browseParent) browseFolder(_scanState.browseParent);
    });
  }
  if ($("btn-browse-select")) {
    $("btn-browse-select").addEventListener("click", () => {
      if (_scanState.browseCurrent) {
        $("scan-path-input").value = _scanState.browseCurrent;
        $("scan-folder-browser").classList.add("hidden");
      }
    });
  }
  if ($("btn-scan-refresh-sessions")) {
    $("btn-scan-refresh-sessions").addEventListener("click", loadRecentAgentSessions);
  }

  async function triggerScanRequest(payload, triggerBtn, busyLabel) {
    $("scan-status").className = "status-msg";
    $("scan-status").textContent = busyLabel;
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      const res = await api("/api/scan", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (res.source_type === "local" && $("scan-path-input") && res.repo_root) {
        $("scan-path-input").value = res.repo_root;
      }
      if ($("scan-folder-browser")) $("scan-folder-browser").classList.add("hidden");
      renderScanResults(res);
      $("scan-status").textContent = `Discovered ${(res.traces || []).length} trace/session(s) and ${(res.tasks || []).length} full-scale codebase task(s).`;
    } catch (e) {
      $("scan-status").className = "status-msg accent-red";
      $("scan-status").textContent = `Error: ${e.message}`;
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  if ($("btn-scan-discover")) {
    $("btn-scan-discover").addEventListener("click", () => {
      const pathVal = ($("scan-path-input")?.value || "").trim();
      triggerScanRequest(
        {
          path: pathVal || null,
          include_traces: true,
          include_agent_sessions: Boolean($("scan-opt-agent")?.checked),
          include_code: Boolean($("scan-opt-code")?.checked),
          max_rows_per_trace: Math.max(0, Number($("scan-opt-max-rows")?.value || 25)),
        },
        $("btn-scan-discover"),
        "Scanning repository files, git diffs & coding-agent sessions (0 API calls)…"
      );
    });
  }

  if ($("btn-scan-discover-url")) {
    $("btn-scan-discover-url").addEventListener("click", () => {
      const urlVal = ($("scan-url-input")?.value || "").trim();
      const refVal = ($("scan-ref-input")?.value || "").trim();
      if (!urlVal) {
        $("scan-status").className = "status-msg accent-red";
        $("scan-status").textContent = "Paste a GitHub / Git repository URL (or owner/repo) first.";
        return;
      }
      triggerScanRequest(
        {
          repo_url: urlVal,
          ref: refVal || null,
          include_traces: true,
          include_agent_sessions: false,
          include_code: Boolean($("scan-opt-code")?.checked),
          max_rows_per_trace: Math.max(0, Number($("scan-opt-max-rows")?.value || 25)),
        },
        $("btn-scan-discover-url"),
        `Shallow-cloning ${urlVal} and scanning codebase (0 LLM API calls)…`
      );
    });
  }

  // QA-79: Pressing Enter in URL, Ref, or local path fields triggers discovery immediately
  ["scan-url-input", "scan-ref-input"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          if ($("btn-scan-discover-url")) $("btn-scan-discover-url").click();
        }
      });
    }
  });
  if ($("scan-path-input")) {
    $("scan-path-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if ($("btn-scan-discover")) $("btn-scan-discover").click();
      }
    });
  }

  if ($("btn-scan-traces-all")) {
    $("btn-scan-traces-all").addEventListener("click", () => {
      document.querySelectorAll(".scan-trace-chk").forEach((c) => { c.checked = true; _scanState.selectedTraceIds.add(c.dataset.traceId); });
      _estimateSelectedCost();
    });
  }
  if ($("btn-scan-traces-none")) {
    $("btn-scan-traces-none").addEventListener("click", () => {
      document.querySelectorAll(".scan-trace-chk").forEach((c) => { c.checked = false; });
      _scanState.selectedTraceIds.clear();
      _estimateSelectedCost();
    });
  }
  if ($("btn-scan-tasks-all")) {
    $("btn-scan-tasks-all").addEventListener("click", () => {
      document.querySelectorAll(".scan-task-chk").forEach((c) => { c.checked = true; _scanState.selectedTaskIds.add(c.dataset.taskId); });
      _estimateSelectedCost();
    });
  }
  if ($("btn-scan-tasks-none")) {
    $("btn-scan-tasks-none").addEventListener("click", () => {
      document.querySelectorAll(".scan-task-chk").forEach((c) => { c.checked = false; });
      _scanState.selectedTaskIds.clear();
      _estimateSelectedCost();
    });
  }
  ["scan-opt-max-rows", "scan-opt-self-aa", "scan-adhoc-url", "scan-adhoc-model"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("input", _estimateSelectedCost);
    if (el) el.addEventListener("change", _estimateSelectedCost);
  });

  if ($("btn-scan-run")) {
    $("btn-scan-run").addEventListener("click", async () => {
      if (!_scanState.data) return;
      const traceIds = Array.from(_scanState.selectedTraceIds);
      const taskIds = Array.from(_scanState.selectedTaskIds);
      const candLabels = Array.from(_scanState.selectedCandidates);
      const adHoc = [];
      const ahUrl = ($("scan-adhoc-url")?.value || "").trim();
      const ahModel = ($("scan-adhoc-model")?.value || "").trim();
      if (ahUrl && ahModel) {
        const ahLabel = ($("scan-adhoc-label")?.value || "").trim() || ahModel;
        adHoc.push({
          label: ahLabel,
          base_url: ahUrl,
          model: ahModel,
          api_key_env: ($("scan-adhoc-env")?.value || "").trim(),
        });
        candLabels.push(ahLabel);
      }

      $("btn-scan-run").disabled = true;
      $("scan-status").className = "status-msg";
      $("scan-status").textContent = "Running Primary baseline & replaying across selected candidate model(s)…";
      try {
        const res = await api("/api/scan/run", {
          method: "POST",
          body: JSON.stringify({
            scan_id: _scanState.data.scan_id,
            repo_path: _scanState.data.repo_root,
            trace_ids: traceIds,
            task_ids: taskIds,
            candidate_labels: candLabels,
            ad_hoc_candidates: adHoc,
            max_rows_per_trace: Math.max(0, Number($("scan-opt-max-rows")?.value || 25)),
            include_self_baseline: Boolean($("scan-opt-self-aa")?.checked),
          }),
        });
        renderScanComparisonCards(res);
        if (res.active_candidate) state.candidate = res.active_candidate;
        $("scan-status").textContent = `Done: compared ${res.total_captures_added || 0} item(s) across ${(res.comparisons || []).length} model(s).`;
        showToast(`Codebase scan complete: ${res.total_captures_added || 0} capture(s) across ${(res.comparisons || []).length} model(s)`);
        await refreshAll();
      } catch (e) {
        $("scan-status").className = "status-msg accent-red";
        $("scan-status").textContent = `Error: ${e.message}`;
      } finally {
        _estimateSelectedCost();
      }
    });
  }

  async function handleFileUpload(file) {
    if (!file) return;
    $("up-status").textContent = `Uploading ${file.name}…`;
    const content = await file.text();
    try {
      const res = await api("/api/upload", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, content, run_replay: $("up-replay-check").checked }),
      });
      const skipNote = res.skipped > 0 ? ` (skipped ${res.skipped} bad line(s): ${(res.warnings || []).slice(0, 2).join("; ")})` : "";
      $("up-status").textContent = `Imported ${res.imported} log row(s)${skipNote}.`;
      showToast(`Imported ${res.imported} log row(s)${res.skipped > 0 ? ` (${res.skipped} skipped)` : ""}`);
      if (!res.skipped) $("modal-upload").classList.add("hidden");
      await refreshAll();
    } catch (e) {
      $("up-status").textContent = `Error: ${e.message}`;
    }
  }
  $("file-input").addEventListener("change", (e) => handleFileUpload(e.target.files[0]));
  const dz = $("dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); handleFileUpload(e.dataTransfer.files[0]); });

  // Replay Diverged & Copy helpers
  $("btn-replay-diverged").addEventListener("click", async () => {
    showToast("Replaying diverged captures…");
    try {
      const res = await api("/api/replay", {
        method: "POST",
        body: JSON.stringify({ only_diverged: true, source_candidate: state.candidate || null }),
      });
      showToast(`Replayed ${res.replayed} case(s) (${res.cache_hits || 0} cached)`);
      await refreshAll();
    } catch (e) {
      showToast(e.message);
    }
  });

  const baselineBtn = $("btn-run-baseline");
  if (baselineBtn) {
    baselineBtn.addEventListener("click", async () => {
      showToast("Running Primary vs Primary A/A self-baseline…");
      try {
        const res = await api("/api/baseline", { method: "POST", body: JSON.stringify({}) });
        const pct = res.summary ? res.summary.parity_pct : 0;
        showToast(`Primary A/A Self-Baseline: ${pct}% across ${res.replayed} capture(s)`);
        await refreshAll();
      } catch (e) {
        showToast(e.message);
      }
    });
  }

  $("btn-run-judge").addEventListener("click", async () => {
    showToast("Running opt-in AI Judge on ambiguous text diffs…");
    try {
      const res = await api("/api/judge", {
        method: "POST",
        body: JSON.stringify({ candidate: state.candidate || null, limit: 10 }),
      });
      if (res.judged === 0 && res.errors === 0) {
        showToast("No unreviewed ambiguous plain-text diffs to judge.");
      } else {
        showToast(`AI Judge: ${res.acceptable} acceptable, ${res.regressions} regression(s) (${res.cache_hits} cached)`);
      }
      await refreshAll();
    } catch (e) {
      showToast(e.message);
    }
  });

  // 1-Click Auto-Bridge & Prove Modal
  let _lastBridgeProof = null;
  function _verdictCls(v) {
    return v === "READY_TO_SWITCH" ? "ok" : (v === "REVIEW_DIVERGENCES" || v === "LOW_SAMPLE" ? "warn" : (v === "DO_NOT_SWITCH" ? "bad" : "neutral"));
  }
  async function openAutoBridgeModal() {
    const modal = $("modal-bridge");
    if (!modal) return;
    _lastBridgeProof = null;
    modal.classList.remove("hidden");
    $("bridge-loading").classList.remove("hidden");
    $("bridge-results").classList.add("hidden");
    $("bridge-status").textContent = "";
    $("btn-bridge-apply").disabled = true;
    const isEnabled = Boolean(state.summary && state.summary.bridge_enabled);
    $("btn-bridge-disable").classList.toggle("hidden", !isEnabled);
    try {
      const res = await api("/api/bridge/prove", {
        method: "POST",
        body: JSON.stringify({ candidate: state.candidate || null }),
      });
      _lastBridgeProof = res;
      $("bridge-loading").classList.add("hidden");
      $("bridge-results").classList.remove("hidden");
      $("bridge-mode-note").textContent = res.mode_label || "Auto-Bridge proof completed.";

      const b = res.before || {};
      const a = res.after || {};
      $("bridge-before-parity").textContent = b.compared > 0 ? `${Number(b.parity_pct || 0).toFixed(1)}%` : "—";
      $("bridge-before-verdict").textContent = (b.verdict || "NO_DATA").replace(/_/g, " ");
      $("bridge-before-verdict").className = `verdict-pill ${_verdictCls(b.verdict)}`;
      $("bridge-before-sub").textContent = `${b.matched || 0}/${b.compared || 0} matched · ${b.diverged || 0} diverged${b.incompatible ? ` · ${b.incompatible} incompatible` : ""}`;

      $("bridge-after-parity").textContent = a.compared > 0 ? `${Number(a.parity_pct || 0).toFixed(1)}%` : "—";
      $("bridge-after-verdict").textContent = (a.verdict || "NO_DATA").replace(/_/g, " ");
      $("bridge-after-verdict").className = `verdict-pill ${_verdictCls(a.verdict)}`;
      $("bridge-after-sub").textContent = `${a.matched || 0}/${a.compared || 0} matched · ${a.diverged || 0} diverged${a.incompatible ? ` · ${a.incompatible} incompatible` : ""}`;

      const fEntries = Object.entries(res.fixed_by_type || {});
      if ((res.fixed_count || 0) > 0) {
        const detail = fEntries.map(([k, v]) => `${v} ${k}`).join(", ");
        $("bridge-fixed-summary").textContent = `✓ Proven fix on ${res.fixed_count} of ${res.tested_count} failing capture(s): ${detail}`;
        $("bridge-fixed-summary").className = "bridge-fixed-summary";
      } else if (res.profile && (res.profile.rationale || []).length > 0) {
        $("bridge-fixed-summary").textContent = "Compatibility shims synthesized (enable & run live traffic or Replay Diverged to verify request-side shims).";
        $("bridge-fixed-summary").className = "bridge-fixed-summary mono-muted";
      } else {
        $("bridge-fixed-summary").textContent = "No bridgeable formatting or parameter failures detected for this candidate.";
        $("bridge-fixed-summary").className = "bridge-fixed-summary mono-muted";
      }

      const rats = (res.profile && res.profile.rationale) || [];
      $("bridge-rationale-list").innerHTML = rats.length
        ? rats.map((r) => `<li>${esc(r)}</li>`).join("")
        : `<li class="mono-muted">No compatibility shims needed.</li>`;
      $("bridge-profile-json").textContent = JSON.stringify(res.profile || {}, null, 2);
      $("btn-bridge-apply").disabled = rats.length === 0;
    } catch (e) {
      $("bridge-loading").classList.add("hidden");
      $("bridge-status").textContent = `Error: ${e.message}`;
    }
  }
  if ($("btn-auto-bridge")) $("btn-auto-bridge").addEventListener("click", openAutoBridgeModal);
  if ($("btn-bridge-apply")) {
    $("btn-bridge-apply").addEventListener("click", async () => {
      if (!_lastBridgeProof || !_lastBridgeProof.profile) return;
      try {
        await api("/api/bridge/apply", {
          method: "POST",
          body: JSON.stringify({
            candidate: state.candidate || _lastBridgeProof.candidate || null,
            enabled: true,
            profile: _lastBridgeProof.profile,
            save_yaml: true,
          }),
        });
        $("modal-bridge").classList.add("hidden");
        showToast("Auto-Bridge enabled live on Candidate (Primary untouched)");
        await refreshAll();
      } catch (e) {
        $("bridge-status").textContent = `Error: ${e.message}`;
      }
    });
  }
  if ($("btn-bridge-disable")) {
    $("btn-bridge-disable").addEventListener("click", async () => {
      try {
        await api("/api/bridge/apply", {
          method: "POST",
          body: JSON.stringify({
            candidate: state.candidate || null,
            enabled: false,
            save_yaml: true,
          }),
        });
        $("modal-bridge").classList.add("hidden");
        showToast("Auto-Bridge disabled");
        await refreshAll();
      } catch (e) {
        $("bridge-status").textContent = `Error: ${e.message}`;
      }
    });
  }

  $("btn-copy-curl").addEventListener("click", () => {
    if (!state.selectedDetail) return;
    const payload = JSON.stringify({ model: state.selectedDetail.primary.model, messages: state.selectedDetail.request.messages }, null, 2);
    const cmd = `curl -s ${state.proxyUrl}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '${payload.replace(/'/g, "'\\''")}'`;
    navigator.clipboard?.writeText(cmd);
    showToast("Copied cURL command");
  });

  $("btn-copy-python").addEventListener("click", () => {
    if (!state.selectedDetail) return;
    const msgs = JSON.stringify(state.selectedDetail.request.messages, null, 2);
    const code = `from openai import OpenAI\nclient = OpenAI(base_url="${state.proxyUrl}")\nresp = client.chat.completions.create(model="${state.selectedDetail.primary.model}", messages=${msgs})\nprint(resp.choices[0].message.content)`;
    navigator.clipboard?.writeText(code);
    showToast("Copied Python snippet");
  });

  // Export Menu
  $("btn-export").addEventListener("click", (e) => {
    e.stopPropagation();
    $("export-menu").classList.toggle("hidden");
  });
  document.addEventListener("click", () => $("export-menu").classList.add("hidden"));
  $("export-menu").querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.export;
      if (kind === "markdown") {
        window.open(`/api/export/markdown?candidate=${encodeURIComponent(state.candidate)}&monthly_volume=${state.monthlyVolume}`, "_blank");
      } else if (kind === "jsonl") {
        window.open("/api/export/jsonl", "_blank");
      } else if (kind === "jsonl-diverged") {
        window.open("/api/export/jsonl?only_diverged=true", "_blank");
      }
    });
  });

  $("btn-clear-all").addEventListener("click", async () => {
    if (!window.confirm("Permanently delete ALL captured requests and shadow results from SQLite?")) return;
    await api("/api/clear", { method: "POST", body: "{}" });
    state.candidate = "";
    state.selectedId = null;
    state.selectedDetail = null;
    showToast("Cleared all captured traffic");
    await refreshAll();
  });

  // Modal Close + Keyboard Shortcuts
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
  });

  document.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === "/") { e.preventDefault(); $("search-input").focus(); }
    else if (e.key === "a") setVerdict("acceptable");
    else if (e.key === "r") setVerdict("regression");
    else if (e.key === "j" || e.key === "k") {
      const idx = state.captures.findIndex((c) => c.id === state.selectedId);
      if (idx >= 0) {
        const next = e.key === "j" ? Math.min(state.captures.length - 1, idx + 1) : Math.max(0, idx - 1);
        selectCapture(state.captures[next].id);
      }
    }
  });

  // Initial Load, Real-Time SSE Push (/api/events), Focus Refresh & Fallback Polling
  updateSnippets();
  refreshAll();

  let _evtSrc = null;
  let _sseRetryTimer = null;
  function connectLiveEvents() {
    if (typeof EventSource === "undefined") return;
    if (_evtSrc) {
      try { _evtSrc.close(); } catch {}
      _evtSrc = null;
    }
    try {
      const es = new EventSource("/api/events");
      _evtSrc = es;
      es.addEventListener("update", () => scheduleRefresh(120));
      es.onmessage = () => scheduleRefresh(120);
      es.onerror = () => {
        if (_evtSrc === es) {
          try { es.close(); } catch {}
          _evtSrc = null;
        }
        if (_sseRetryTimer === null) {
          _sseRetryTimer = setTimeout(() => {
            _sseRetryTimer = null;
            connectLiveEvents();
          }, 3000);
        }
      };
    } catch {}
  }
  connectLiveEvents();

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") scheduleRefresh(0);
  });
  window.addEventListener("focus", () => scheduleRefresh(0));
  window.addEventListener("beforeunload", () => {
    if (_evtSrc) {
      try { _evtSrc.close(); } catch {}
    }
  });

  // Fallback polling runs even if SSE disconnects or the window was backgrounded
  setInterval(() => scheduleRefresh(0), 3000);
})();
