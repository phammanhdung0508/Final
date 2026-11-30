import type { Dispatch, FormEvent, SetStateAction } from 'react';
import { demo, money } from '../api';
import type { Filters, Store } from '../api';

type Props = {
  store: Store; draft: Filters; setDraft: Dispatch<SetStateAction<Filters>>; text: string; setText: (text: string) => void;
  budgetInput: string; setBudgetInput: (value: string) => void; brands: string[]; loading: boolean; choices: number[];
  chooseBudget: (amount: number) => void; submitText: (event: FormEvent) => void; submitFilters: (event: FormEvent) => void;
};

function Pills<T extends string>({ legend, options, value, onPick }:
  { legend: string; options: [T, string][]; value: T; onPick: (value: T) => void }) {
  return <div className="pill-row" role="group" aria-label={legend}>
    <span className="pill-label" aria-hidden="true">{legend}</span>
    {options.map(([option, text]) => <button type="button" key={option} className={`pill${option === value ? ' on' : ''}`}
      aria-pressed={option === value} onClick={() => onPick(option)}>{text}</button>)}
  </div>;
}

export function Needs(p: Props) {
  const { draft, setDraft } = p;
  const budgetTag = p.budgetInput && `${money(Math.round(Number(p.budgetInput) * 100))} total`;
  const used = [draft.goal, budgetTag, draft.sound && `${draft.sound} preferred`,
    draft.brand, draft.amp && 'Amp included', draft.cable && 'Cable included'].filter(Boolean);
  const set = (patch: Partial<Filters>) => setDraft({ ...draft, ...patch });
  return <>
    <h1 className="big">What are you looking for?</h1>
    <p className="lede">Tell us what you want or set filters below.</p>
    <div className="needs-layout">
      <section className="needs-panel">
        <form onSubmit={p.submitText}>
          <label htmlFor="needs" className="strong">Describe the guitar you want</label>
          <textarea id="needs" required maxLength={250} placeholder={demo} value={p.text} onChange={e => p.setText(e.target.value)} />
          <button className="brick" disabled={p.loading}>Find guitars</button>
        </form>
        {p.choices.length > 0 && <fieldset><legend>What's your total budget?</legend>
          {p.choices.map(amount => <button className="pill" key={amount} onClick={() => p.chooseBudget(amount)}>
            Up to {money(amount)} total</button>)}
        </fieldset>}
        {used.length > 0 && <p className="used">Current filters:
          {used.map(text => <span className="chip" key={String(text)}>{text}</span>)}</p>}
      </section>
      <form className="needs-panel needs-filters" onSubmit={p.submitFilters}>
        <h2>Filters</h2>
        <div className="pill-row"><label className="pill-label" htmlFor="budget">Total budget ($)</label>
          <input id="budget" type="number" min="1" step="0.01" max="999999.99" value={p.budgetInput}
            onChange={e => p.setBudgetInput(e.target.value)} /></div>
        <Pills legend="Hand" value={draft.hand} onPick={hand => set({ hand })}
          options={[['right', 'Right-handed'], ['left', 'Left-handed'], ['any', 'Any hand']]} />
        <Pills legend="Sound" value={draft.sound} onPick={sound => set({ sound })}
          options={[['', 'Any sound'], ['bright', 'Bright'], ['warm', 'Warm']]} />
        <div className="pill-row" role="group" aria-label="Extras"><span className="pill-label" aria-hidden="true">Extras</span>
          <button type="button" className={`pill${draft.amp ? ' on' : ''}`} aria-pressed={draft.amp}
            onClick={() => set({ amp: !draft.amp })}>Amp included</button>
          <button type="button" className={`pill${draft.cable ? ' on' : ''}`} aria-pressed={draft.cable}
            onClick={() => set({ cable: !draft.cable })}>Cable included</button>
        </div>
        <div className="pill-row"><label className="pill-label" htmlFor="brand">Brand</label>
          <select id="brand" value={draft.brand} onChange={e => set({ brand: e.target.value })}>
            <option value="">Any brand</option>{p.brands.map(b => <option key={b}>{b}</option>)}</select></div>
        <button className="brick">See matching guitars</button>
      </form>
    </div>
  </>;
}
