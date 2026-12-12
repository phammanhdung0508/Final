import { useCallback, useEffect, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import {
  emptyFilters, getVocOptions, getVocSession, loginVoc, logoutVoc, readVocAddress, writeVocAddress,
} from './api';
import type { AssistantChartContext, VocAddress, VocFilters, VocPage, VocOptions } from './api';
import { CustomerInsights } from './CustomerInsights';
import { FeedbackExplorer } from './FeedbackExplorer';
import { IssueDetail } from './IssueDetail';
import { ProductInvestigation } from './ProductInvestigation';
import { AskVoc } from './AskVoc';
import { DemoShopperProfile } from './DemoShopperProfile';
import { DemoShoppers } from './DemoShoppers';
import './voc.css';

type Props = { onExit: () => void };

function useVocAddress(): [VocAddress, (page: VocPage, filters: VocFilters, replace?: boolean,
  returnPage?: Exclude<VocPage, 'login'>, profileRef?: string, returnTopic?: string) => void] {
  const [address, setAddress] = useState(() => readVocAddress());
  useEffect(() => {
    const onPopState = () => setAddress(readVocAddress());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);
  return [address, writeVocAddress];
}

function StaffLogin({ onLogin, error, loading }: {
  onLogin: (password: string) => Promise<void>; error: string; loading: boolean;
}) {
  const [password, setPassword] = useState('');
  async function submit(event: FormEvent) {
    event.preventDefault();
    await onLogin(password);
    setPassword('');
  }
  return <main className="voc-login-wrap">
    <section className="voc-login-card" aria-labelledby="voc-login-title">
      <p className="voc-eyebrow">Fretline staff</p>
      <h1 id="voc-login-title">Customer insights</h1>
      <p className="voc-muted">Sign in with the local staff key to review customer feedback.</p>
      {error && <p role="alert" className="voc-alert">{error}</p>}
      <form onSubmit={submit} className="voc-login-form">
        <label htmlFor="voc-staff-key">Staff key</label>
        <input id="voc-staff-key" type="password" autoComplete="current-password" value={password}
          onChange={event => setPassword(event.target.value)} required />
        <button className="voc-primary" type="submit" disabled={loading || !password}>
          {loading ? 'Checking key…' : 'Open Customer Insights'}
        </button>
      </form>
      <button className="link voc-back-link" onClick={() => history.back()}>Back</button>
    </section>
  </main>;
}

function Shell({ children, page, options, onNavigate, onExit, onSignOut }: {
  children: ReactNode; page: VocPage; options: VocOptions;
  onNavigate: (page: VocPage) => void; onExit: () => void; onSignOut: () => void;
}) {
  return <div className="voc-shell">
    <header className="voc-header">
      <button className="voc-brand" onClick={() => onNavigate('overview')} aria-label="Customer insights overview">
        <span className="voc-brand-mark" aria-hidden="true">F</span>
        <span><strong>Fretline</strong><small>Customer insights</small></span>
      </button>
      <nav className="voc-nav" aria-label="Customer insights">
        <button className={page === 'overview' ? 'active' : ''} aria-current={page === 'overview' ? 'page' : undefined}
          onClick={() => onNavigate('overview')}>Overview</button>
        <button className={page === 'explorer' ? 'active' : ''} aria-current={page === 'explorer' ? 'page' : undefined}
          onClick={() => onNavigate('explorer')}>Feedback explorer</button>
        <button className={page === 'shoppers' || page === 'shopper' ? 'active' : ''}
          aria-current={page === 'shoppers' || page === 'shopper' ? 'page' : undefined}
          aria-label="Customers" onClick={() => onNavigate('shoppers')}>Customers</button>
      </nav>
      <div className="voc-header-actions">
        <span className="voc-staff-badge"><span aria-hidden="true" />Staff session</span>
        <button className="voc-quiet-button" onClick={onSignOut}>Sign out</button>
        <button className="voc-store-link" onClick={onExit}>Back to store</button>
      </div>
    </header>
    <main className="voc-main">{children}</main>
    <footer className="voc-footer">
      <span>Amazon Reviews 2023 · Musical Instruments</span>
      <span>{options.sources.length ? 'Review data is historical.' : ''} Ratings are not sentiment scores.</span>
    </footer>
  </div>;
}

export function CustomerInsightsApp({ onExit }: Props) {
  const [address, navigate] = useVocAddress();
  const [staff, setStaff] = useState<boolean | null>(null);
  const [sessionError, setSessionError] = useState('');
  const [loginError, setLoginError] = useState('');
  const [loggingIn, setLoggingIn] = useState(false);
  const [options, setOptions] = useState<VocOptions>();
  const [optionsError, setOptionsError] = useState('');
  const [chartContext, setChartContext] = useState<AssistantChartContext | null>(null);
  const updateChartContext = useCallback((value: AssistantChartContext) => setChartContext(value), []);
  useEffect(() => {
    let active = true;
    getVocSession().then(session => {
      if (active) setStaff(session.is_staff);
    }).catch(error => {
      if (active) setSessionError(error instanceof Error ? error.message : 'Could not check staff access.');
    });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (staff !== true) return;
    let active = true;
    getVocOptions().then(value => {
      if (active) setOptions(value);
    }).catch(error => {
      if (active) setOptionsError(error instanceof Error ? error.message : 'Could not load VOC filters.');
    });
    return () => { active = false; };
  }, [staff]);
  useEffect(() => {
    if (address.page !== 'overview') setChartContext(null);
  }, [address.page]);
  useEffect(() => {
    if (staff === false && address.page !== 'login') {
      navigate('login', address.filters, true, address.page, address.profileRef);
    }
    if (staff === true && address.page === 'login') {
      navigate(address.returnPage || 'overview', address.returnPage ? address.filters : emptyFilters, true);
    }
  }, [staff, address.page, address.filters, address.returnPage, address.profileRef, navigate]);

  async function signIn(password: string) {
    setLoggingIn(true);
    setLoginError('');
    try {
      await loginVoc(password);
      setStaff(true);
      const targetPage = address.page === 'login' ? address.returnPage || 'overview' : address.page;
      const targetFilters = address.page === 'login' && !address.returnPage ? emptyFilters : address.filters;
      navigate(targetPage, targetFilters, true, undefined, address.profileRef);
    } catch (error) {
      setLoginError(error instanceof Error ? error.message : 'Staff sign-in failed.');
    } finally {
      setLoggingIn(false);
    }
  }

  async function signOut() {
    await logoutVoc().catch(() => undefined);
    setStaff(false);
    setOptions(undefined);
    navigate('login', emptyFilters);
  }

  if (staff === null) return <main className="voc-login-wrap">
    <p role="status" className="voc-loading">{sessionError || 'Checking staff access…'}</p>
    {sessionError && <button className="voc-primary" onClick={() => window.location.reload()}>Retry</button>}
  </main>;
  if (!staff) return <StaffLogin onLogin={signIn} error={loginError || sessionError} loading={loggingIn} />;
  if (!options) return <main className="voc-login-wrap">
    <p role={optionsError ? 'alert' : 'status'} className={optionsError ? 'voc-alert' : 'voc-loading'}>
      {optionsError || 'Loading customer insight filters…'}
    </p>
    {optionsError && <button className="voc-primary" onClick={() => window.location.reload()}>Retry</button>}
  </main>;

  const go = (page: VocPage, filters = address.filters, replace = false, profileRef?: string, returnTopic?: string) =>
    navigate(page, filters, replace, undefined, profileRef, returnTopic);
  let content: ReactNode;
  if (address.page === 'issue') {
    content = <IssueDetail filters={address.filters} onNavigate={go}
      onBack={() => go('overview', { ...address.filters, topic: address.returnTopic ?? address.filters.topic })} />;
  } else if (address.page === 'explorer') {
    content = <FeedbackExplorer filters={address.filters} options={options} onNavigate={go} />;
  } else if (address.page === 'product') {
    content = <ProductInvestigation filters={address.filters} options={options} onNavigate={go} />;
  } else if (address.page === 'shoppers') {
    content = <DemoShoppers filters={address.filters} onNavigate={go} />;
  } else if (address.page === 'shopper') {
    content = <DemoShopperProfile filters={address.filters} profileRef={address.profileRef} onNavigate={go} />;
  } else {
    content = <CustomerInsights filters={address.filters} options={options} onNavigate={go}
      onChartContext={updateChartContext}
      onSelectIssue={filters => go('issue', filters, false, undefined, address.filters.topic)} />;
  }
  const assistantPage = address.page === 'login' ? 'overview' : address.page;
  const showAssistant = address.page !== 'shoppers' && address.page !== 'shopper';
  const workspace = <div className="voc-workspace-content">
    {optionsError && <p className="voc-alert" role="alert">{optionsError}</p>}
    {content}
  </div>;
  return <Shell page={address.page} options={options} onNavigate={page => go(page)} onExit={onExit} onSignOut={signOut}>
    {showAssistant ? <div className="voc-workspace">
      {workspace}
      <aside className="voc-workspace-assistant" aria-label="Ask VOC assistant">
        <AskVoc page={assistantPage} filters={address.filters} chart={chartContext}
          available={options.assistant_available} onNavigate={go} />
      </aside>
    </div> : workspace}
  </Shell>;
}
