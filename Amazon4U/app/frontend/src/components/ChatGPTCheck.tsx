import { useRef, useState } from 'react';
import { request, RequestError } from '../api';

export function ChatGPTCheck() {
  const sent = useRef(false);
  const [status, setStatus] = useState('');
  const [locked, setLocked] = useState(false);

  async function runCheck() {
    if (sent.current) return;
    sent.current = true;
    setLocked(true);
    setStatus('Checking ChatGPT…');
    try {
      const { passed } = await request<{ passed: boolean }>('/api/chatgpt-check', {});
      setStatus(passed ? 'ChatGPT found the made-up guitar and answered.' : 'The ChatGPT check did not pass.');
    } catch (error) {
      if (error instanceof RequestError && error.status === 403) {
        setStatus('Open the store in the same browser you used to sign in.');
      } else if (error instanceof RequestError && error.status === 409) {
        setStatus('The one-time check has already started.');
      } else {
        setStatus('Could not get the check result. No automatic retry was sent.');
      }
    }
  }

  return <section className="note-tag connection-check" aria-labelledby="chatgpt-check-heading">
    <h2 id="chatgpt-check-heading">ChatGPT connection check</h2>
    <p>This sends one fixed question and one made-up listing. Store chat is not enabled.</p>
    <button className="brick" disabled={locked} onClick={() => void runCheck()}>Run one-time check</button>
    <p role="status">{status}</p>
  </section>;
}
