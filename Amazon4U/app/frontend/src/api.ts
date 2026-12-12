import type { Account } from './account';
export type Filters = {
  budget: number | null; hand: string; brand: string; amp: boolean; cable: boolean;
  sound: string; goal: string; model: string; context: string | null;
};
export type Review = { id: number; stars: number; title: string; body: string; timestamp_ms: number };
export type SpecEvidence = {
  status: 'listing' | 'not_listed' | 'conflict'; value: unknown; source: string; filterValue?: string; filterSource?: string;
};
export type ReviewPage = { items: Review[]; page: number; pages: number };
export type Guitar = {
  parent_asin: string; title: string; name: string; pickup: string;
  setup: { part: string; name: string; price: number; included: boolean }[];
  price: number; setup_total: number; brand: string; hand: string;
  needed: { name: string; price: number }[]; sound_line: string; specs: Record<string, string>; features: string[];
  description: string[]; unsure: number; quote?: { id: number; stars: number; sentence: string }; fails?: string;
  histogram?: Record<string, number>; photo: string | null; specEvidence: Record<string, SpecEvidence>;
};
export type Results = {
  items: Guitar[]; close: Guitar[]; matched: number; within: number; fixes: [string, number][]; youSaid: string[]; revision: string;
};
export type CompareItem = ArchiveItem & { name: string; reviews: number; specs: Record<string, string> };
export type Compare = { items: CompareItem[]; rows: string[]; summary: string[] };
export type CartProduct = { parent_asin: string; name: string; price: number | null; photo: string | null };
export type CartLine = CartProduct & { quantity: number; unavailable?: boolean };
export type Cart = { items: CartLine[]; expired: boolean };
export type CartUpdate = { quantity: number; item: CartProduct; setup: Pick<Guitar, 'needed' | 'unsure'> | null };
export const CART_LIMIT = 10;
export type Interpreted = { filters: Omit<Filters, 'model' | 'context'>; youSaid: string[]; budgetChoices: number[]; context: string };
export type ArchiveItem = { id: string; title: string; category: string; price: number | null; guided: boolean; photo: string | null };
export type ArchiveDetail = ArchiveItem & { description: string[]; features: string[]; categoryPath: string[];
  specs: Record<string, unknown>; histogram: Record<string, number> };
export type ArchivePage = { items: ArchiveItem[]; total: number; page: number; pages: number; categories: string[] };
export type Address = { filters: Filters; view: string; ids: string[]; product: string | null; review: string | null;
  q: string; category: string; catalogPage: number };

export type Store = {
  state: Address;
  account: Account;
  go: (view: string, patch?: Partial<Address>) => void;
  select: (asin: string) => void;
  productPage: (item: Guitar, review?: number) => void;
  add: (id: string) => void;
};

export const blank: Filters = {
  budget: null, hand: 'right', brand: '', amp: false, cable: false, sound: '', goal: '', model: '', context: null,
};
export const demo = 'First guitar for my 12-year-old. About $250 total. They want to play rock.';
const keys = Object.keys(blank) as (keyof Filters)[];
export const money = (n: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(n / 100);
export const label: Record<string, string> = { hand: 'Hand', brand: 'Brand', amp: 'Amp included', cable: 'Cable included' };
export const specs: [string, string][] = [
  ['Brand', 'Brand'], ['Hand Orientation', 'Hand'], ['Body Material', 'Body wood'],
  ['Guitar Bridge System', 'Bridge'], ['Fretboard Material', 'Fretboard wood'], ['Neck Material Type', 'Neck wood'],
];
export const pickups: Record<string, string> = {
  'single-coil': 'Single-coil', humbucker: 'Humbucker', mixed: 'Humbucker + single-coils', 'not listed': 'Not listed',
};

export class RequestError extends Error {
  constructor(readonly status: number, detail?: string) { super(detail ?? `The request failed (${status}).`); }
}

export async function request<T>(path: string, body?: unknown, method = 'POST'): Promise<T> {
  const init = body === undefined ? undefined
    : { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const response = await fetch(path, init);
  if (!response.ok) {
    if (path === '/api/live-shopping-chat') {
      const error = await response.json().catch(() => null);
      throw new RequestError(response.status, typeof error?.detail === 'string' ? error.detail : undefined);
    }
    throw new RequestError(response.status);
  }
  return response.json();
}

export function address(): Address {
  const p = new URLSearchParams(location.search);
  const budget = p.get('budget');
  const filters: Filters = {
    budget: budget && /^\d{1,8}$/.test(budget) ? Number(budget) : null,
    hand: ['left', 'any'].includes(p.get('hand') || '') ? p.get('hand')! : 'right',
    brand: p.get('brand') || '',
    amp: p.get('amp') === 'true', cable: p.get('cable') === 'true',
    sound: p.get('sound') || '', goal: p.get('goal') || '', model: p.get('model') || '',
    context: /^[A-Za-z0-9_-]{22}$/.test(p.get('context') || '') ? p.get('context') : null,
  };
  const ids = [...new Set(p.getAll('id'))].slice(0, 4);
  const catalogPage = p.get('page') || '';
  return { filters, view: p.get('view') || 'browse', ids, product: p.get('product'), review: p.get('review'),
    q: (p.get('q') || '').slice(0, 120), category: (p.get('category') || '').slice(0, 80),
    catalogPage: /^[1-9]\d{0,7}$/.test(catalogPage) ? Number(catalogPage) : 1 };
}

export function navigate(state: Address) {
  const p = new URLSearchParams();
  p.set('view', state.view);
  for (const key of keys) if (state.filters[key] !== blank[key]) p.set(key, String(state.filters[key]));
  for (const id of state.ids) p.append('id', id);
  if (state.product) p.set('product', state.product);
  if (state.review) p.set('review', state.review);
  if (state.q) p.set('q', state.q);
  if (state.category) p.set('category', state.category);
  if (state.catalogPage > 1) p.set('page', String(state.catalogPage));
  history.pushState(null, '', '?' + p.toString());
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export const withinBudget = (item: Guitar, budget: number) => item.setup_total <= budget;
