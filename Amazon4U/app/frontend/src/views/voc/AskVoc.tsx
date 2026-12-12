import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { askVoc } from './api';
import type { AssistantChart, AssistantChartContext, AssistantCitation, AssistantReply, VocFilters, VocPage } from './api';

type Message = { role: 'user'; text: string } | { role: 'assistant'; reply: AssistantReply };

type Props = {
  page: Exclude<VocPage, 'login'>;
  filters: VocFilters;
  chart: AssistantChartContext | null;
  available: boolean;
  onNavigate: (page: VocPage, filters?: VocFilters) => void;
};

function Citation({ item }: { item: AssistantCitation }) {
  const details = item.details ? JSON.stringify(item.details, null, 2) : '';
  return <details className={`voc-assistant-source voc-assistant-source-${item.kind}`}>
    <summary><strong>{item.id}</strong> · {item.label}</summary>
    <p className="voc-assistant-source-meta">{item.source}</p>
    {item.kind === 'review' && <>
      <p className="voc-assistant-source-meta">
        {item.product_title} · {item.product_id} · {item.rating}★ · {item.date}
        {item.verified ? ' · verified purchase' : ' · not verified'}
      </p>
      {item.title && <h4>{item.title}</h4>}
      {item.excerpt && <blockquote>{item.excerpt}</blockquote>}
      {item.truncated && <p className="voc-assistant-source-meta">Excerpt shortened; open the product’s reviews for the full comment.</p>}
    </>}
    {(item.kind === 'analytics' || item.kind === 'graph') && details &&
      <pre className="voc-assistant-source-data">{details}</pre>}
    {item.kind === 'product' && <p>{item.product_title} · {item.product_id}</p>}
  </details>;
}

const CHART_WORKER_SOURCE = [
  'self.onmessage = function (event) {',
  '  const canvas = event.data.canvas;',
  '  try {',
  '    for (const name of ["Worker", "SharedWorker", "OffscreenCanvas"]) {',
  '      try { Object.defineProperty(self, name, { value: undefined, configurable: false }); } catch {}',
  '    }',
  '    const rawContext = canvas.getContext("2d");',
  '    const safeCanvas = Object.freeze({ width: canvas.width, height: canvas.height });',
  '    let ctx;',
  '    ctx = new Proxy(rawContext, {',
  '      get(target, key) {',
  '        if (key === "canvas") return safeCanvas;',
  '        if (key === "valueOf") return () => ctx;',
  '        const value = Reflect.get(target, key, target);',
  '        return typeof value === "function" ? value.bind(target) : value;',
  '      },',
  '      set(target, key, value) {',
  '        if (key === "canvas") return false;',
  '        return Reflect.set(target, key, value, target);',
  '      }',
  '    });',
  '    const run = new Function("ctx", "width", "height", "data", "fetch", "XMLHttpRequest", "WebSocket", "Worker", "SharedWorker", "importScripts", "document", "window", "self", "globalThis", "navigator", "location", "localStorage", "sessionStorage", "postMessage", "setTimeout", "setInterval", "clearTimeout", "clearInterval", "requestAnimationFrame", "\\\"use strict\\\";\\n" + event.data.script);',
  '    run(ctx, canvas.width, canvas.height, event.data.data, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined);',
  '    const pixels = rawContext.getImageData(0, 0, canvas.width, canvas.height).data;',
  '    let visibleMarks = false;',
  '    for (let i = 0; i < pixels.length; i += 4) {',
  '      if (pixels[i + 3] > 0 && (pixels[i] < 250 || pixels[i + 1] < 250 || pixels[i + 2] < 250)) {',
  '        visibleMarks = true;',
  '        break;',
  '      }',
  '    }',
  '    if (!visibleMarks) throw new Error("The chart script produced no visible marks.");',
  '    const bitmap = canvas.transferToImageBitmap();',
  '    self.postMessage({ type: "done", bitmap: bitmap }, [bitmap]);',
  '  } catch (error) {',
  '    self.postMessage({ type: "error", message: String(error && error.message || "Chart rendering failed").slice(0, 180) });',
  '  }',
  '};',
].join('\n');

const CHART_FRAME_SOURCE = `<!doctype html>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; font-src 'none'; media-src 'none'; object-src 'none'; frame-src 'none'; worker-src blob:; base-uri 'none'; form-action 'none'">
<style>html,body{margin:0;background:#fff;font:14px sans-serif}canvas{display:block;width:100%;height:auto;max-height:34rem}</style>
<canvas id="chart" width="960" height="560"></canvas>
<script>
(function () {
  const workerSource = ${JSON.stringify(CHART_WORKER_SOURCE)};
  function report(error) {
    parent.postMessage({ type: 'voc-chart-result', error: error || '' }, '*');
  }
  window.addEventListener('message', function (event) {
    if (event.source !== parent || !event.data || event.data.type !== 'voc-chart-draw') return;
    const canvas = document.getElementById('chart');
    if (typeof OffscreenCanvas !== 'function' || typeof OffscreenCanvas.prototype.transferToImageBitmap !== 'function') {
      report('This browser cannot run the isolated 2D chart renderer.');
      return;
    }
    let worker;
    let workerUrl;
    let timer;
    let finished = false;
    function finish(error) {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      if (worker) worker.terminate();
      if (workerUrl) URL.revokeObjectURL(workerUrl);
      report(error || '');
    }
    try {
      workerUrl = URL.createObjectURL(new Blob([workerSource], { type: 'text/javascript' }));
      worker = new Worker(workerUrl);
      worker.onmessage = function (result) {
        if (result.data && result.data.type === 'done') {
          try {
            const context = canvas.getContext('2d');
            if (!context || !result.data.bitmap) throw new Error('The chart image could not be transferred.');
            context.drawImage(result.data.bitmap, 0, 0);
            result.data.bitmap.close();
            finish('');
          } catch (error) {
            if (result.data.bitmap) result.data.bitmap.close();
            finish(String(error && error.message || 'The chart could not be displayed.').slice(0, 180));
          }
        } else if (result.data && result.data.type === 'error') finish(String(result.data.message || 'Chart rendering failed').slice(0, 180));
      };
      worker.onerror = function () { finish('The chart script could not be rendered.'); };
      timer = setTimeout(function () { finish('The chart script exceeded its time limit.'); }, 600);
      const offscreen = new OffscreenCanvas(canvas.width, canvas.height);
      worker.postMessage({ script: event.data.script, data: event.data.data, canvas: offscreen }, [offscreen]);
    } catch (error) {
      finish(String(error && error.message || 'The isolated chart renderer could not start').slice(0, 180));
    }
  }, { once: true });
})();
</script>`;

function GeneratedChart({ chart }: { chart: AssistantChart }) {
  const frame = useRef<HTMLIFrameElement>(null);
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState('Preparing chart…');
  const [error, setError] = useState('');

  useEffect(() => {
    function receive(event: MessageEvent) {
      if (event.source !== frame.current?.contentWindow || event.data?.type !== 'voc-chart-result') return;
      const message = typeof event.data.error === 'string' ? event.data.error : 'Chart rendering failed.';
      setError(message);
      setStatus(message ? 'Chart could not be rendered.' : 'Chart rendered.');
    }
    window.addEventListener('message', receive);
    return () => window.removeEventListener('message', receive);
  }, []);

  useEffect(() => {
    if (!ready) return;
    frame.current?.contentWindow?.postMessage({ type: 'voc-chart-draw', script: chart.script, data: chart.data }, '*');
  }, [ready, chart]);

  return <section className="voc-assistant-chart" aria-label={`Generated chart: ${chart.title}`}>
    <h3>{chart.title}</h3>
    <iframe ref={frame} title={`Generated chart: ${chart.title}`} sandbox="allow-scripts"
      referrerPolicy="no-referrer" srcDoc={CHART_FRAME_SOURCE} onLoad={() => setReady(true)} />
    {error && <p role="alert" className="voc-alert">{error}</p>}
    <p className="voc-assistant-source-meta" role="status">{status}</p>
    <p className="voc-assistant-source-meta">Chart dataset: {chart.evidence_id}. See the cited source for its filters and sample sizes.</p>
    <details><summary>View generated chart script</summary><pre className="voc-assistant-source-data">{chart.script}</pre></details>
  </section>;
}

export function AskVoc({ page, filters, chart, available, onNavigate }: Props) {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [expanded, setExpanded] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const openButtonRef = useRef<HTMLButtonElement>(null);
  const questionRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (expanded && dialog && !dialog.open) {
      dialog.showModal();
      questionRef.current?.focus();
    } else if (!expanded && dialog?.open) {
      dialog.close();
    }
  }, [expanded]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text || loading || !available) return;
    setQuestion('');
    setError('');
    setMessages(current => [...current, { role: 'user', text }]);
    const screen = {
      page,
      filters: {
        date_from: filters.date_from || null,
        date_to: filters.date_to || null,
        source: filters.source || null,
        topic: filters.topic || null,
        product_id: filters.product_id || null,
        rating: filters.rating,
        verified: filters.verified,
        q: filters.q,
      },
      chart: page === 'overview' ? chart : null,
    };
    setLoading(true);
    try {
      const reply = await askVoc(text, screen);
      setMessages(current => [...current, { role: 'assistant', reply }]);
      if (reply.date_filter) {
        onNavigate(page, { ...filters, date_from: reply.date_filter.date_from, date_to: reply.date_filter.date_to });
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Ask VOC could not answer.');
    } finally {
      setLoading(false);
    }
  }

  function navigate(reply: AssistantReply) {
    if (!reply.navigation) return;
    const next = { ...filters };
    if (reply.navigation.product_id) next.product_id = reply.navigation.product_id;
    if (reply.navigation.topic_id) next.topic = reply.navigation.topic_id;
    if (reply.navigation.rating) next.rating = [...new Set([...next.rating, reply.navigation.rating])].sort();
    onNavigate(reply.navigation.page, next);
  }

  const conversation = <>
    <div className="voc-assistant-messages" role="log" aria-live="polite" aria-relevant="additions">
      {messages.length === 0 && <p className="voc-assistant-welcome">I can compare review periods, find original comments, and explain supported product facts. I’ll show the sources I use.</p>}
      {messages.map((message, index) => message.role === 'user'
        ? <div className="voc-assistant-message voc-assistant-user" key={`user-${index}`}><strong>You</strong><p>{message.text}</p></div>
        : <article className="voc-assistant-message voc-assistant-reply" key={`assistant-${index}`}>
          <strong>Ask VOC</strong>
          <p className="voc-assistant-answer">{message.reply.answer}</p>
          {message.reply.chart && <GeneratedChart chart={message.reply.chart} />}
          {message.reply.citations.length > 0 && <div className="voc-assistant-sources" aria-label="Answer sources">
            <h3>Sources</h3>{message.reply.citations.map(item => <Citation key={item.id} item={item} />)}
          </div>}
          {message.reply.navigation && <button className="voc-quiet-button" onClick={() => navigate(message.reply)}>
            {message.reply.navigation.page === 'product' ? 'Open product investigation'
              : message.reply.navigation.page === 'issue' ? 'Open issue details'
                : message.reply.navigation.page === 'overview' ? 'Open overview' : 'Read matching reviews'}
          </button>}
        </article>)}
      {loading && <p className="voc-loading" role="status">Checking the selected data…</p>}
    </div>
    {error && <p role="alert" className="voc-alert">{error}</p>}
    <form className="voc-assistant-form" onSubmit={submit}>
      <label htmlFor="voc-assistant-question">Your question</label>
      <textarea ref={questionRef} id="voc-assistant-question" maxLength={1000} rows={3} value={question}
        onChange={event => setQuestion(event.target.value)} placeholder="What changed in sound-quality reviews this month?"
        disabled={!available || loading} />
      <div className="voc-assistant-form-footer"><span>{question.length}/1000</span>
        <button className="voc-primary" type="submit" disabled={!available || loading || !question.trim()}>
          {loading ? 'Investigating…' : 'Ask VOC'}
        </button>
      </div>
    </form>
  </>;
  const panelNote = 'Ask about this dashboard, its reviews, or supported product facts. Questions, current dashboard scope, and retrieved evidence are sent to ChatGPT.';
  const assistantOffline = !available && <p className="voc-alert" role="status">Ask VOC is offline for this app run. Start the staff app with <code>make demo-voc</code>.</p>;

  return <>
    <section className="voc-panel voc-ask-panel" aria-labelledby="voc-ask-title">
      <div className="voc-panel-heading">
        <div><p className="voc-eyebrow">Staff assistant</p><h2 id="voc-ask-title">Ask VOC</h2></div>
        <span className="voc-count">Read-only</span>
        <button ref={openButtonRef} className="voc-quiet-button voc-ask-expand" type="button"
          aria-haspopup="dialog" aria-controls="voc-ask-dialog" onClick={() => setExpanded(true)}>Open full chat</button>
      </div>
      <p className="voc-panel-note">{panelNote}</p>
      {assistantOffline}
      {expanded ? <p className="voc-assistant-compact-status" role="status">Chat is open in the larger pop-up.</p>
        : <div className="voc-assistant-conversation">{conversation}</div>}
    </section>
    <dialog ref={dialogRef} id="voc-ask-dialog" className="voc-chat-dialog" aria-labelledby="voc-ask-dialog-title"
      onClose={() => { setExpanded(false); openButtonRef.current?.focus(); }}
      onClick={event => { if (event.target === event.currentTarget) setExpanded(false); }}>
      <section className="voc-panel voc-ask-panel voc-ask-dialog-panel">
        <div className="voc-panel-heading">
          <div><p className="voc-eyebrow">Staff assistant</p><h2 id="voc-ask-dialog-title">Ask VOC</h2></div>
          <span className="voc-count">Read-only</span>
          <button className="voc-quiet-button voc-ask-close" type="button"
            onClick={() => setExpanded(false)}>Close full chat</button>
        </div>
        <p className="voc-panel-note">{panelNote}</p>
        {assistantOffline}
        {expanded && <div className="voc-assistant-conversation voc-assistant-conversation-expanded">{conversation}</div>}
      </section>
    </dialog>
  </>;
}
